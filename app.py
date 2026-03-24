import eventlet
eventlet.monkey_patch()
from flask import Flask, render_template, request, jsonify, redirect, url_for, session
from flask_socketio import SocketIO, emit, join_room, leave_room
import cv2
import numpy as np
import base64
import os
import json
from datetime import datetime
from functools import wraps

from utils.face_detection import FaceDetector
from utils.face_recognition import FaceRecognizer
from utils.eye_gaze import EyeGazeTracker
from utils.multi_person import MultiPersonDetector
from utils.object_detection import ObjectDetector
from utils.mouth_detection import MouthMovementDetector
from config import ADMIN_USERNAME, ADMIN_PASSWORD, DATA_DIR, STUDENTS_FILE, VIOLATIONS_FILE, USE_SSL
from fpdf import FPDF
from flask import send_file
import io

# Set eventlet async mode
# eventlet.monkey_patch() already called at top

app = Flask(__name__)
app.secret_key = 'exam_proctor_secret_2024'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='eventlet')
face_detector    = FaceDetector()
face_recognizer  = FaceRecognizer()
eye_tracker      = EyeGazeTracker()
multi_person_det = MultiPersonDetector()
object_det       = ObjectDetector()
mouth_detector   = MouthMovementDetector()
last_violation_time = {} # student_id -> {code -> timestamp}

# ─── Helpers ──────────────────────────────────────────────────────────────────
def load_json(path, default):
    if os.path.exists(path):
        try:
            with open(path, 'r') as f:
                content = f.read().strip()
                if not content:
                    return default
                return json.loads(content)
        except (json.JSONDecodeError, Exception) as e:
            print(f"[JSON] Load error at {path}: {e}")
            return default
    return default

def save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'student_id' not in session:
            return redirect(url_for('student_login'))
        return f(*args, **kwargs)
    return decorated

def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'admin' not in session:
            return redirect(url_for('admin_login'))
        return f(*args, **kwargs)
    return decorated

def decode_frame(image_data):
    try:
        if ',' not in image_data:
            return None
        img_bytes = base64.b64decode(image_data.split(',')[1])
        nparr = np.frombuffer(img_bytes, np.uint8)
        return cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    except Exception:
        return None

# ─── Public Routes ────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

# ─── Student Auth ─────────────────────────────────────────────────────────────
@app.route('/student_login', methods=['GET', 'POST'])
def student_login():
    if request.method == 'POST':
        data = request.get_json()
        sid  = data.get('student_id', '').strip()
        students = load_json(STUDENTS_FILE, {})
        if sid in students:
            # Reset proctoring flow flags for new session
            session['student_id']   = sid
            session['student_name'] = students[sid]['name']
            session.pop('face_verified', None)
            session.pop('mobile_verified', None)
            session.pop('system_ready', None)
            return jsonify({'success': True, 'name': students[sid]['name']})
        return jsonify({'success': False, 'message': 'Student ID not registered. Please register first.'})
    return render_template('student_login.html')

@app.route('/student_logout')
def student_logout():
    session.pop('student_id', None)
    session.pop('student_name', None)
    return redirect(url_for('index'))

# ─── Admin Auth ───────────────────────────────────────────────────────────────
@app.route('/admin', methods=['GET', 'POST'])
def admin_login():
    error = None
    if request.method == 'POST':
        u = request.form.get('username', '')
        p = request.form.get('password', '')
        if u == ADMIN_USERNAME and p == ADMIN_PASSWORD:
            session['admin'] = True
            return redirect(url_for('dashboard'))
        error = 'Invalid credentials'
    return render_template('admin_login.html', error=error)

@app.route('/admin_logout')
def admin_logout():
    session.pop('admin', None)
    return redirect(url_for('index'))

# ─── Registration ─────────────────────────────────────────────────────────────
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        data         = request.get_json()
        student_id   = data.get('student_id', '').strip()
        student_name = data.get('student_name', '').strip()
        image_data   = data.get('image', '')

        if not all([student_id, student_name, image_data]):
            return jsonify({'success': False, 'message': 'All fields are required.'})

        frame = decode_frame(image_data)
        if frame is None:
            return jsonify({'success': False, 'message': 'Invalid image data.'})

        face_present, face_count, _ = face_detector.detect(frame.copy())
        if not face_present:
            return jsonify({'success': False, 'message': 'No face detected. Ensure your face is clearly visible.'})
        if face_count > 1:
            return jsonify({'success': False, 'message': 'Multiple faces detected. Only one person allowed.'})

        ok, msg = face_recognizer.register_student(student_id, student_name, frame)
        if not ok:
            return jsonify({'success': False, 'message': msg})

        students = load_json(STUDENTS_FILE, {})
        students[student_id] = {
            'name': student_name,
            'registered_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        save_json(STUDENTS_FILE, students)
        return jsonify({'success': True, 'message': f'Student {student_name} registered successfully!'})

    return render_template('register.html')

# ─── Exam ─────────────────────────────────────────────────────────────────────
@app.route('/verify_face')
@login_required
def verify_face():
    # If face already verified, skip to next step
    if session.get('face_verified'):
        return redirect(url_for('mobile_setup'))
    return render_template('verify_face.html', student_id=session.get('student_id'))

@app.route('/mobile_setup')
@login_required
def mobile_setup():
    if not session.get('face_verified'):
        return redirect(url_for('verify_face'))
    if session.get('mobile_verified'):
        return redirect(url_for('system_prep'))
    return render_template('mobile_setup.html', 
                           student_id=session.get('student_id'),
                           local_ip=get_local_ip(),
                           use_ssl=USE_SSL)

@app.route('/api/verify_mobile', methods=['POST'])
@login_required
def api_verify_mobile():
    # Simple check for now: if secondary camera is streaming, it's verified
    # In a real app, we might check for student presence here too
    session['mobile_verified'] = True
    return jsonify({'success': True})

@app.route('/system_prep')
@login_required
def system_prep():
    if not session.get('mobile_verified'):
        return redirect(url_for('mobile_setup'))
    if session.get('system_ready'):
        return redirect(url_for('exam'))
    return render_template('system_prep.html', student_id=session.get('student_id'))

@app.route('/api/system_ready', methods=['POST'])
@login_required
def api_system_ready():
    session['system_ready'] = True
    return jsonify({'success': True})

@app.route('/api/verify_face', methods=['POST'])
@login_required
def api_verify_face():
    data = request.get_json()
    image_data = data.get('image', '')
    if not image_data:
        return jsonify({'success': False, 'message': 'No image provided'})

    frame = decode_frame(image_data)
    if frame is None:
        return jsonify({'success': False, 'message': 'Invalid image data'})
    student_id = session.get('student_id')

    # Detect face
    face_present, face_count, _ = face_detector.detect(frame.copy())
    if not face_present:
        return jsonify({'success': False, 'message': 'No face detected in frame'})
    if face_count > 1:
        return jsonify({'success': False, 'message': 'Multiple faces detected!'})

    # Recognize face
    recognized, identity, confidence = face_recognizer.recognize(frame.copy(), student_id)
    print(f"[EYEPROCTOR] Face Verification: Register/Expected: {student_id} | Recognized: {identity} | Similarity Score: {confidence} | Match: {recognized}", flush=True)
    
    if recognized:
        session['face_verified'] = True
        return jsonify({'success': True, 'message': 'Identity verified successfully!'})
    else:
        return jsonify({'success': False, 'message': f'Face does not match registered student. (Score: {confidence:.1f})'})

import socket
def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except:
        return '127.0.0.1'

@app.route('/exam')
@login_required
def exam():
    if not session.get('system_ready'):
        return redirect(url_for('system_prep'))
    return render_template('exam.html',
                           student_id=session.get('student_id'),
                           student_name=session.get('student_name'),
                           local_ip=get_local_ip(),
                           use_ssl=USE_SSL)

@app.route('/proctor_frame', methods=['POST'])
def proctor_frame():
    data       = request.get_json()
    student_id = data.get('student_id', session.get('student_id', 'unknown'))
    image_data = data.get('image', '')
    secondary_image_data = data.get('secondary_image', '')

    if not image_data:
        return jsonify({'error': 'No image data'})

    frame = decode_frame(image_data)
    if frame is None:
        return jsonify({'error': 'Decoding failed'})
        
    results    = {}
    violations = []

    # 1. Face Detection
    try:
        face_present, face_count, _ = face_detector.detect(frame.copy())
        results['face_detected'] = face_present
        results['face_count']    = face_count
        if not face_present:
            violations.append({'code': 'NO_FACE', 'msg': 'No face detected'})
    except Exception as e:
        results['face_detected'] = False

    # 2. Face Recognition
    try:
        if results.get('face_detected'):
            recognized, identity, confidence = face_recognizer.recognize(frame.copy(), student_id)
            print(f"[EYEPROCTOR] Face Recognition: {student_id} vs {identity} (Similarity: {confidence})", flush=True)
            results['identity']   = identity
            results['confidence'] = round(float(confidence), 2)
            if not recognized:
                violations.append({'code': 'WRONG_PERSON', 'msg': f'Unrecognized face'})
        else:
            results['identity'] = 'N/A'
    except Exception as e:
        results['identity'] = 'Error'

    # 3. Eye Gaze
    try:
        gaze_dir, _ = eye_tracker.track(frame.copy())
        results['gaze_direction'] = gaze_dir
        if gaze_dir in ['LEFT', 'RIGHT', 'UP']:
            violations.append({'code': 'GAZE_AWAY', 'msg': f'Looking {gaze_dir}'})
    except Exception:
        results['gaze_direction'] = 'UNKNOWN'

    # 4. Multiple Person
    try:
        person_count, _ = multi_person_det.detect(frame.copy())
        results['person_count'] = person_count
        if person_count > 1:
            violations.append({'code': 'MULTI_PERSON', 'msg': f'{person_count} persons detected'})
    except Exception:
        results['person_count'] = 1

    # 5. Object Detection
    try:
        detected_objs, _ = object_det.detect(frame.copy())
        results['detected_objects'] = detected_objs
        for obj in detected_objs:
            violations.append({'code': f'OBJECT_{obj.upper()}', 'msg': f'{obj.title()} detected'})
    except Exception:
        results['detected_objects'] = []

    # 6. Mouth Movement
    try:
        mouth_moving, mar, _ = mouth_detector.detect(frame.copy())
        results['mouth_moving'] = mouth_moving
        results['mar_score']    = round(float(mar), 3)
        if mouth_moving:
            violations.append({'code': 'MOUTH_MOVE', 'msg': 'Mouth movement detected'})
    except Exception:
        results['mouth_moving'] = False

    # 7. Secondary Camera Check
    if secondary_image_data:
        try:
            sec_frame = decode_frame(secondary_image_data)
            if sec_frame is not None:
                # Use Multi-Person Detection
                sec_person_count, _ = multi_person_det.detect(sec_frame.copy())
            
            # Fallback: If 0 persons found, try Face Detection as it's more sensitive for selfie-shots
                sec_face_present = False
                if sec_person_count == 0:
                    sec_face_present, _, _ = face_detector.detect(sec_frame.copy())
                
                results['secondary_person_count'] = sec_person_count
            
            if sec_person_count > 1:
                violations.append({'code': 'SEC_MULTI_PERSON', 'msg': f'{sec_person_count} persons in secondary cam'})
            elif sec_person_count == 0 and not sec_face_present:
                # Sensitive check: log if no person/face found for > 10s
                last_sec_none = last_violation_time.get(student_id, {}).get('SEC_NO_PERSON')
                if not last_sec_none or (now - last_sec_none).total_seconds() > 10:
                    violations.append({'code': 'SEC_NO_PERSON', 'msg': 'No person in secondary cam'})
        except Exception as e:
            print(f"Error in secondary cam processing: {e}")
            results['secondary_person_count'] = -1
    else:
        results['secondary_person_count'] = -1

    # Log with debouncing (don't log same code within 10 seconds)
    if violations:
        now = datetime.now()
        log_needed = []
        if student_id not in last_violation_time:
            last_violation_time[student_id] = {}
        
        for v in violations:
            code = v['code']
            last_time = last_violation_time[student_id].get(code)
            if not last_time or (now - last_time).total_seconds() > 10:
                log_needed.append(v)
                last_violation_time[student_id][code] = now

        if log_needed:
            log = load_json(VIOLATIONS_FILE, [])
            log.append({
                'student_id'  : student_id,
                'student_name': session.get('student_name', 'Unknown'),
                'timestamp'   : now.strftime('%Y-%m-%d %H:%M:%S'),
                'violations'  : log_needed
            })
            save_json(VIOLATIONS_FILE, log[-500:])

    results['violations']      = violations
    results['violation_count'] = len(violations)
    results['timestamp']       = datetime.now().strftime('%H:%M:%S')
    return jsonify(results)

@app.route('/admin/export_violations/<student_id>')
@admin_required
def export_violations(student_id):
    violations = load_json(VIOLATIONS_FILE, [])
    student_violations = [v for v in violations if v['student_id'] == student_id]
    students = load_json(STUDENTS_FILE, {})
    student_name = students.get(student_id, {}).get('name', 'Unknown Student')

    pdf = FPDF()
    pdf.add_page()
    
    # Header
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, "EYEPROCTOR - VIOLATION REPORT", ln=True, align='C')
    pdf.ln(10)
    
    # Student Info
    pdf.set_font("Arial", '', 12)
    pdf.cell(0, 10, f"Student Name: {student_name}", ln=True)
    pdf.cell(0, 10, f"Student ID: {student_id}", ln=True)
    pdf.cell(0, 10, f"Report Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
    pdf.ln(10)
    
    # Table Header
    pdf.set_font("Arial", 'B', 10)
    pdf.cell(40, 10, "Timestamp", 1)
    pdf.cell(150, 10, "Violations", 1)
    pdf.ln()
    
    # Table Rows
    pdf.set_font("Arial", '', 9)
    for entry in student_violations:
        ts = entry['timestamp']
        v_msgs = ", ".join([v['msg'] for v in entry['violations']])
        
        # Multi-line cell for violations
        x = pdf.get_x()
        y = pdf.get_y()
        pdf.cell(40, 10, ts, 1)
        pdf.multi_cell(150, 10, v_msgs, 1)
    
    # Output as bytes directly
    pdf_bytes = pdf.output()
    if isinstance(pdf_bytes, str):
        pdf_bytes = pdf_bytes.encode('latin-1')
    
    out = io.BytesIO(pdf_bytes)
    out.seek(0)
    
    return send_file(out, 
                     mimetype='application/pdf', 
                     as_attachment=True, 
                     download_name=f"Violations_{student_id}.pdf")

@app.route('/log_violation', methods=['POST'])
@login_required
def log_violation():
    data = request.get_json()
    student_id = session.get('student_id', 'unknown')
    msg = data.get('msg', 'Unknown violation')
    code = data.get('code', 'MANUAL_VIOLATION')
    
    log = load_json(VIOLATIONS_FILE, [])
    log.append({
        'student_id'  : student_id,
        'student_name': session.get('student_name', 'Unknown'),
        'timestamp'   : datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'violations'  : [{'code': code, 'msg': msg}]
    })
    save_json(VIOLATIONS_FILE, log[-500:])
    return jsonify({'success': True})

@app.route('/upload_screen_recording', methods=['POST'])
@login_required
def upload_screen_recording():
    if 'video' not in request.files:
        return jsonify({'error': 'No video file'})
    file = request.files['video']
    student_id = session.get('student_id', 'unknown')
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"{student_id}_{timestamp}.webm"
    filepath = os.path.join(DATA_DIR, 'recordings', filename)
    file.save(filepath)
    return jsonify({'success': True, 'filename': filename})

# ─── WebRTC Signaling (Mobile Camera) ─────────────────────────────────────────
@app.route('/mobile_cam/<student_id>')
def mobile_cam(student_id):
    return render_template('mobile_cam.html', student_id=student_id)

@socketio.on('join_rt_room')
def handle_join_room(data):
    room = data.get('room')
    if room:
        join_room(room)
        print(f"[Socket] Client joined room: {room}", flush=True)
        # Notify others in the room that a new peer has joined (for WebRTC re-handshake)
        emit('peer_joined', {'room': room}, to=room, include_self=False)

@socketio.on('proctoring_stopped')
def handle_proctoring_stopped(data):
    room = data.get('room')
    if room:
        print(f"[Socket] Proctoring terminated for room: {room}", flush=True)
        emit('proctoring_stopped', {}, to=room, include_self=False)

@socketio.on('offer')
def handle_offer(data):
    emit('offer', data, to=data['room'], include_self=False)

@socketio.on('answer')
def handle_answer(data):
    emit('answer', data, to=data['room'], include_self=False)

@socketio.on('ice_candidate')
def handle_ice_candidate(data):
    emit('ice_candidate', data, to=data['room'], include_self=False)

# ─── Admin Dashboard ──────────────────────────────────────────────────────────
@app.route('/dashboard')
@admin_required
def dashboard():
    violations = load_json(VIOLATIONS_FILE, [])
    students   = load_json(STUDENTS_FILE, {})
    return render_template('dashboard.html',
                           violations=violations[-100:],
                           students=students,
                           total_students=len(students),
                           total_violations=len(violations))

@app.route('/api/violations')
@admin_required
def api_violations():
    return jsonify(load_json(VIOLATIONS_FILE, [])[-100:])

@app.route('/api/clear_violations', methods=['POST'])
@admin_required
def clear_violations():
    save_json(VIOLATIONS_FILE, [])
    return jsonify({'success': True})

@app.route('/api/students')
@admin_required
def api_students():
    return jsonify(load_json(STUDENTS_FILE, {}))

if __name__ == '__main__':
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(os.path.join(DATA_DIR, 'recordings'), exist_ok=True)
    os.makedirs('models', exist_ok=True)
    ip = get_local_ip()
    if USE_SSL:
        cert_path = os.path.join(DATA_DIR, 'cert.pem')
        key_path = os.path.join(DATA_DIR, 'key.pem')
        if not os.path.exists(cert_path) or not os.path.exists(key_path):
            try:
                from werkzeug.serving import make_ssl_devcert
                make_ssl_devcert(os.path.join(DATA_DIR, 'cert'), host='localhost')
                # make_ssl_devcert generates 'cert.crt' and 'cert.key' if base is 'cert'
                # but 'cert.pem' and 'key.pem' is cleaner for naming. 
                # Let's use the explicit files produced:
                if os.path.exists(os.path.join(DATA_DIR, 'cert.crt')):
                    os.rename(os.path.join(DATA_DIR, 'cert.crt'), cert_path)
                    os.rename(os.path.join(DATA_DIR, 'cert.key'), key_path)
            except ImportError:
                print("Error: For SSL, Install 'pyOpenSSL' or using a pre-generated certificate.")
        
        ssl_args = {'certfile': cert_path, 'keyfile': key_path}
    else:
        ssl_args = {}

    print(f"WARNING: Using {'Ad-hoc SSL' if USE_SSL else 'HTTP'}. {'Your browser will show a security warning.' if USE_SSL else ''}")
    print(f"Connect to your exams on: http{'s' if USE_SSL else ''}://localhost:5000")
    print(f"Connect your mobile camera via: http{'s' if USE_SSL else ''}://{ip}:5000/mobile_cam/<student_id>")
    
    socketio.run(app, debug=False, host='0.0.0.0', port=5000, **ssl_args)
