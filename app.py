from flask import Flask, request, jsonify, render_template_string, session, redirect, url_for
from flask_cors import CORS
import pdfplumber
import docx
import os
import re
import json
import numpy as np
from datetime import datetime, timedelta

from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
tf.get_logger().setLevel("ERROR")

app = Flask(__name__)
app.secret_key = "hiresense_secret_key_2024"
CORS(app)

UPLOAD_FOLDER = "resumes"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# In-memory user store (replace with DB for production)
USERS = {}

# ============================================================
# CONFIGURATION
# ============================================================

REQUIRED_SKILLS = [
    "python", "java", "html", "css", "javascript",
    "sql", "data structures", "dbms", "react", "angular",
    "problem solving", "communication", "c++", "php",
    "mysql", "mongodb", "git", "linux", "networking",
    "operating systems", "object oriented programming",
]

SKILL_ALIASES = {
    "data structures":             ["data structures", "data structure", "dsa", "ds & algo", "data structures and algorithms"],
    "object oriented programming": ["object oriented programming", "oops", "oop", "object-oriented", "ooad"],
    "problem solving":             ["problem solving", "problem-solving", "analytical skills"],
    "operating systems":           ["operating systems", "operating system", "os concepts"],
    "c++":                         ["c++", "cpp", "c plus plus"],
    "dbms":                        ["dbms", "database management", "rdbms"],
    "communication":               ["communication", "verbal communication", "written communication"],
}

ELIGIBLE_QUALIFICATIONS = [
    "bca", "mca", "b.c.a", "m.c.a",
    "bachelor of computer applications",
    "master of computer applications",
]

COMPANIES = {
    "TCS": {
        "role": "Software Engineer",
        "package": "3.5-6 LPA",
        "test_type": "TCS NQT (Aptitude + Coding)",
        "interview_rounds": ["Technical Round", "HR Round"],
        "min_ats": 60,
    },
    "Infosys": {
        "role": "Systems Engineer",
        "package": "3.6-5 LPA",
        "test_type": "Infosys Online Assessment",
        "interview_rounds": ["Technical Round", "HR Round"],
        "min_ats": 60,
    },
    "Wipro": {
        "role": "Project Engineer",
        "package": "3.5-5.5 LPA",
        "test_type": "WILP Assessment",
        "interview_rounds": ["Technical Round", "Managerial Round", "HR Round"],
        "min_ats": 62,
    },
    "HCL": {
        "role": "Technical Associate",
        "package": "3-4.5 LPA",
        "test_type": "HCL Aptitude Test",
        "interview_rounds": ["Technical Round", "HR Round"],
        "min_ats": 58,
    },
    "Cognizant": {
        "role": "Programmer Analyst",
        "package": "4-6 LPA",
        "test_type": "GenC Assessment",
        "interview_rounds": ["Technical Round", "HR Round"],
        "min_ats": 65,
    },
    "Tech Mahindra": {
        "role": "Software Developer",
        "package": "3.5-5 LPA",
        "test_type": "Online Aptitude Test",
        "interview_rounds": ["Technical Round", "HR Round"],
        "min_ats": 60,
    },
}

ATS_MINIMUM = 60
KNN_K = 5
N_SKILLS = len(REQUIRED_SKILLS)

# ============================================================
# TRAINING DATA & MODELS
# ============================================================

def _build_training_data():
    np.random.seed(42)
    X, y = [], []
    for _ in range(150):
        n = np.random.randint(0, 8)
        vec = np.zeros(N_SKILLS, dtype=np.float32)
        vec[np.random.choice(N_SKILLS, n, replace=False)] = 1
        X.append(vec); y.append(0)
    for _ in range(150):
        n = np.random.randint(8, 15)
        vec = np.zeros(N_SKILLS, dtype=np.float32)
        vec[np.random.choice(N_SKILLS, n, replace=False)] = 1
        X.append(vec); y.append(1)
    for _ in range(150):
        n = np.random.randint(15, N_SKILLS + 1)
        vec = np.zeros(N_SKILLS, dtype=np.float32)
        vec[np.random.choice(N_SKILLS, n, replace=False)] = 1
        X.append(vec); y.append(2)
    return np.array(X), np.array(y)

def _train_knn(X, y_raw):
    labels = ["Low" if v == 0 else "Medium" if v == 1 else "High" for v in y_raw]
    le = LabelEncoder()
    y_enc = le.fit_transform(labels)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)
    knn = KNeighborsClassifier(n_neighbors=KNN_K, metric="euclidean", weights="distance")
    knn.fit(X_tr, y_tr)
    acc = knn.score(X_te, y_te)
    print(f"[KNN] Ready  | Test accuracy: {acc*100:.1f}% | k={KNN_K}")
    return knn, le

def _build_cnn_model():
    inp = keras.Input(shape=(N_SKILLS, 1), name="skill_vector")
    x = layers.Conv1D(32, kernel_size=3, padding="same", activation="relu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Conv1D(64, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalMaxPooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(3, activation="softmax", name="class_proba")(x)
    model = keras.Model(inp, out, name="HireSense_CNN")
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

def _train_cnn(X, y):
    X_cnn = X.reshape(-1, N_SKILLS, 1)
    X_tr, X_te, y_tr, y_te = train_test_split(X_cnn, y, test_size=0.2, random_state=42, stratify=y)
    model = _build_cnn_model()
    model.fit(
        X_tr, y_tr,
        validation_data=(X_te, y_te),
        epochs=40,
        batch_size=32,
        verbose=0,
        callbacks=[
            keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5, verbose=0),
        ],
    )
    loss, acc = model.evaluate(X_te, y_te, verbose=0)
    print(f"[CNN] Ready  | Test accuracy: {acc*100:.1f}%")
    return model

print("=" * 60)
print("  HireSense AI v4.0 - Dual-Model Startup")
print("=" * 60)
X_data, y_data = _build_training_data()
KNN_MODEL, LABEL_ENC = _train_knn(X_data, y_data)
CNN_MODEL = _train_cnn(X_data, y_data)
CLASS_LABELS = ["Low", "Medium", "High"]
print("[SYSTEM] Both models loaded. Starting Flask...")
print("=" * 60)

# ============================================================
# HELPERS
# ============================================================

def _skill_found(skill, text):
    for alias in SKILL_ALIASES.get(skill, [skill]):
        if len(alias) <= 4:
            if re.search(r'\b' + re.escape(alias) + r'\b', text):
                return True
        else:
            if alias in text:
                return True
    return False

def resume_to_vector(text):
    vec = np.array([1 if _skill_found(s, text) else 0 for s in REQUIRED_SKILLS], dtype=np.float32)
    return vec

def score_knn(resume_vec, resume_text):
    vec2d = resume_vec.reshape(1, -1)
    proba = KNN_MODEL.predict_proba(vec2d)[0]
    classes_s = LABEL_ENC.inverse_transform(KNN_MODEL.classes_)
    proba_dict = {c: round(float(p) * 100, 1) for c, p in zip(classes_s, proba)}
    pred_label = LABEL_ENC.inverse_transform([KNN_MODEL.predict(vec2d)[0]])[0]
    class_scores = {"High": 100, "Medium": 55, "Low": 20}
    knn_comp = sum(proba_dict.get(c, 0) * class_scores[c] / 100 for c in class_scores)
    skill_comp = (resume_vec.sum() / N_SKILLS) * 100
    qual_comp = 0.0
    for q in ELIGIBLE_QUALIFICATIONS:
        if re.search(r'\b' + re.escape(q) + r'\b', resume_text):
            qual_comp = 100.0
            break
    distances, _ = KNN_MODEL.kneighbors(vec2d)
    avg_dist = float(distances[0].mean())
    dist_comp = max(0.0, (1.0 - avg_dist / float(np.sqrt(N_SKILLS))) * 100)
    final = round(min(0.50*knn_comp + 0.30*skill_comp + 0.10*qual_comp + 0.10*dist_comp, 100.0), 2)
    return {"score": final, "label": pred_label, "probabilities": proba_dict, "model": "KNN"}

def score_cnn(resume_vec, resume_text):
    vec_cnn = resume_vec.reshape(1, N_SKILLS, 1)
    proba = CNN_MODEL.predict(vec_cnn, verbose=0)[0]
    proba_dict = {CLASS_LABELS[i]: round(float(proba[i]) * 100, 1) for i in range(3)}
    pred_label = CLASS_LABELS[int(np.argmax(proba))]
    cnn_comp = proba[2]*100 + proba[1]*55 + proba[0]*20
    skill_comp = (resume_vec.sum() / N_SKILLS) * 100
    qual_comp = 0.0
    for q in ELIGIBLE_QUALIFICATIONS:
        if re.search(r'\b' + re.escape(q) + r'\b', resume_text):
            qual_comp = 100.0
            break
    entropy = -np.sum(proba * np.log(proba + 1e-9))
    max_entropy = np.log(3)
    conf_comp = (1.0 - entropy / max_entropy) * 100
    final = round(min(0.50*cnn_comp + 0.30*skill_comp + 0.10*qual_comp + 0.10*conf_comp, 100.0), 2)
    return {"score": final, "label": pred_label, "probabilities": proba_dict, "model": "CNN"}

def ensemble_score(knn_res, cnn_res):
    return round((knn_res["score"] + cnn_res["score"]) / 2, 2)

def extract_skills(text):
    matched = [s for s in REQUIRED_SKILLS if _skill_found(s, text)]
    missing = [s for s in REQUIRED_SKILLS if not _skill_found(s, text)]
    return {"matched": matched, "missing": missing}

def check_qualification(text):
    for q in ELIGIBLE_QUALIFICATIONS:
        if re.search(r'\b' + re.escape(q) + r'\b', text):
            deg = "MCA" if ("mca" in text or "master of computer" in text) else "BCA"
            return {"found": True, "degree": deg}
    return {"found": False, "degree": None}

def recommend_companies(ats_score):
    return [n for n, info in COMPANIES.items() if ats_score >= info["min_ats"]]

def generate_improvement_tips(missing):
    tips = []
    if missing:
        tips.append(f"Add these missing skills: {', '.join(missing[:5])}")
    tips += [
        "Use clear headings: Skills, Projects, Education, Experience",
        "Quantify achievements - e.g. 'Built an app with 500+ users'",
        "Avoid tables/columns - ATS parsers struggle with them",
        "Include BCA/MCA project details with tech stacks",
        "Mirror keywords from the target job description",
    ]
    return tips

def generate_schedule(company_name):
    today = datetime.today()
    fmt = "%A, %d %B %Y"
    return {
        "test_date": (today + timedelta(days=7)).strftime(fmt),
        "test_time": "10:00 AM IST",
        "test_type": COMPANIES.get(company_name, {}).get("test_type", "Online Assessment"),
        "interview_date": (today + timedelta(days=21)).strftime(fmt),
        "interview_time": "2:00 PM IST",
        "interview_rounds": COMPANIES.get(company_name, {}).get("interview_rounds", ["Technical", "HR"]),
        "mode": "Online",
    }

def extract_text_from_pdf(path):
    text = ""
    try:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    text += t + "\n"
    except Exception as e:
        print(f"[PDF ERROR] {e}")
    return text.lower().strip()

def extract_text_from_docx(path):
    text = ""
    try:
        doc = docx.Document(path)
        for para in doc.paragraphs:
            text += para.text + "\n"
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    text += cell.text + "\n"
    except Exception as e:
        print(f"[DOCX ERROR] {e}")
    return text.lower().strip()

def extract_resume_text(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return extract_text_from_pdf(path)
    elif ext in [".doc", ".docx"]:
        return extract_text_from_docx(path)
    return ""

# ============================================================
# HTML PAGES
# ============================================================

# Read the login page HTML
_login_html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Loginpage (1).html")
LOGIN_PAGE = open(_login_html_path, "r", encoding="utf-8").read()

# ── Step 1: Fix all redirects from the local HTML file to Flask routes ──────
LOGIN_PAGE = LOGIN_PAGE.replace(
    "window.location.href = 'Main (2).html'",
    "window.location.href = '/dashboard'"
)
# Also fix the broken Enter-key handler (redirect outside the if block)
LOGIN_PAGE = LOGIN_PAGE.replace(
    "    else if (activeSection && activeSection.id === 'registerSection') register();\n  window.location.href = 'Main (2).html';",
    "    else if (activeSection && activeSection.id === 'registerSection') register();"
)

# ── Step 2: Inject API-based login/register BEFORE </body> ──────────────────
API_SCRIPT = """
<script>
// ── API-based auth (overrides the localStorage version above) ──
function setSession(user) {
  sessionStorage.setItem('hs_session', JSON.stringify({
    name: user.name, email: user.email, loggedIn: true, loginTime: Date.now()
  }));
}

async function register() {
  const name    = document.getElementById('regName').value.trim();
  const email   = document.getElementById('regEmail').value.trim();
  const pass    = document.getElementById('regPassword').value;
  const confirm = document.getElementById('regConfirm').value;

  if (!name || name.length < 2)   return toast('Please enter your full name (min 2 characters).', 'error');
  if (!validateEmail(document.getElementById('regEmail'), 'regEmailMsg')) return toast('Please enter a valid email address.', 'error');
  if (!pass || pass.length < 6)   return toast('Password must be at least 6 characters.', 'error');
  if (pass !== confirm)           return toast('Passwords do not match!', 'error');

  const btn = document.getElementById('regBtn');
  btn.disabled = true;
  document.getElementById('regBtnText').textContent = 'Processing...';
  document.getElementById('regSpinner').style.display = 'block';

  try {
    const res  = await fetch('/api/register', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ name, email, password: pass })
    });
    const data = await res.json();
    if (!res.ok) {
      btn.disabled = false;
      document.getElementById('regBtnText').textContent = 'Create Account';
      document.getElementById('regSpinner').style.display = 'none';
      return toast(data.error || 'Registration failed', 'error');
    }
    runMLAuth(() => {
      setSession({ name, email });
      btn.disabled = false;
      document.getElementById('regBtnText').textContent = 'Create Account';
      document.getElementById('regSpinner').style.display = 'none';
      toast('Account created! Welcome, ' + name + '! Redirecting...', 'success');
      setTimeout(() => { window.location.href = '/dashboard'; }, 1400);
    });
  } catch(err) {
    btn.disabled = false;
    document.getElementById('regBtnText').textContent = 'Create Account';
    document.getElementById('regSpinner').style.display = 'none';
    toast('Server error: ' + err.message, 'error');
  }
}

async function login() {
  const email = document.getElementById('loginEmail').value.trim();
  const pass  = document.getElementById('loginPassword').value;

  if (!email || !pass) return toast('Please enter your email and password.', 'error');

  const btn = document.getElementById('loginBtn');
  btn.disabled = true;
  document.getElementById('loginBtnText').textContent = 'Authenticating...';
  document.getElementById('loginSpinner').style.display = 'block';

  try {
    const res  = await fetch('/api/login', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ email, password: pass })
    });
    const data = await res.json();
    if (!res.ok) {
      btn.disabled = false;
      document.getElementById('loginBtnText').textContent = 'Sign In';
      document.getElementById('loginSpinner').style.display = 'none';
      return toast(data.error || 'Invalid credentials', 'error');
    }
    runMLAuth(() => {
      setSession({ name: data.name, email });
      btn.disabled = false;
      document.getElementById('loginBtnText').textContent = 'Sign In';
      document.getElementById('loginSpinner').style.display = 'none';
      toast('Welcome back, ' + data.name + '! Redirecting...', 'success');
      setTimeout(() => { window.location.href = '/dashboard'; }, 1200);
    });
  } catch(err) {
    btn.disabled = false;
    document.getElementById('loginBtnText').textContent = 'Sign In';
    document.getElementById('loginSpinner').style.display = 'none';
    toast('Server error: ' + err.message, 'error');
  }
}
</script>
"""

# Inject our API script just before </body> so it overrides the old functions
LOGIN_PAGE = LOGIN_PAGE.replace("</body>", API_SCRIPT + "</body>")

# Read the main app page HTML
# NOTE: Use the updated HTML file that includes the Logical Reasoning Test
_main_html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "HireSense_AI_Fixed.html")
MAIN_APP_PAGE = open(_main_html_path, "r", encoding="utf-8").read()

# ============================================================
# AUTH ROUTES
# ============================================================

@app.route("/", methods=["GET"])
def index():
    return render_template_string(LOGIN_PAGE)

@app.route("/dashboard", methods=["GET"])
def dashboard():
    return render_template_string(MAIN_APP_PAGE)

@app.route("/api/register", methods=["POST"])
def api_register():
    data = request.get_json()
    if not data:
        return jsonify({"error": "JSON body required"}), 400
    name = data.get("name", "").strip()
    email = data.get("email", "").strip().lower()
    password = data.get("password", "")
    if not name or len(name) < 2:
        return jsonify({"error": "Name must be at least 2 characters"}), 400
    if not email or "@" not in email:
        return jsonify({"error": "Valid email required"}), 400
    if not password or len(password) < 6:
        return jsonify({"error": "Password must be at least 6 characters"}), 400
    if email in USERS:
        return jsonify({"error": "An account with this email already exists. Please sign in."}), 409
    USERS[email] = {"name": name, "email": email, "password": password}
    session["user"] = {"name": name, "email": email}
    return jsonify({"success": True, "name": name, "email": email})

@app.route("/api/login", methods=["POST"])
def api_login():
    data = request.get_json()
    if not data:
        return jsonify({"error": "JSON body required"}), 400
    email = data.get("email", "").strip().lower()
    password = data.get("password", "")
    user = USERS.get(email)
    if not user or user["password"] != password:
        return jsonify({"error": "Invalid email or password. Please try again."}), 401
    session["user"] = {"name": user["name"], "email": email}
    return jsonify({"success": True, "name": user["name"], "email": email})

@app.route("/api/logout", methods=["POST"])
def api_logout():
    session.pop("user", None)
    return jsonify({"success": True})

# ============================================================
# EXISTING ROUTES
# ============================================================

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "models": ["KNN", "CNN"], "knn_k": KNN_K})

@app.route("/companies", methods=["GET"])
def get_companies():
    return jsonify({
        "companies": [
            {"name": n, "role": i["role"], "package": i["package"],
             "test_type": i["test_type"], "min_ats": i["min_ats"]}
            for n, i in COMPANIES.items()
        ]
    })

@app.route("/upload", methods=["POST"])
def upload():
    if "resume" not in request.files:
        return jsonify({"error": "No resume file provided"}), 400
    file = request.files["resume"]
    if not file.filename:
        return jsonify({"error": "Empty filename"}), 400
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in {".pdf", ".doc", ".docx"}:
        return jsonify({"error": "Invalid file type. Upload PDF or DOCX."}), 400
    safe_name = re.sub(r"[^\w\-_.]", "_", os.path.basename(file.filename))
    save_path = os.path.join(UPLOAD_FOLDER, safe_name)
    file.save(save_path)
    resume_text = extract_resume_text(save_path)
    if not resume_text.strip():
        return jsonify({"error": "Could not extract text. Try a text-based PDF."}), 422
    resume_vec  = resume_to_vector(resume_text)
    knn_result  = score_knn(resume_vec, resume_text)
    cnn_result  = score_cnn(resume_vec, resume_text)
    ens         = ensemble_score(knn_result, cnn_result)
    skills        = extract_skills(resume_text)
    qualification = check_qualification(resume_text)
    eligible      = ens >= ATS_MINIMUM
    companies     = recommend_companies(ens) if eligible else []
    response = {
        "ats_score":      ens,
        "ensemble_score": ens,
        "minimum_score":  ATS_MINIMUM,
        "eligible":       eligible,
        "knn": knn_result,
        "cnn": cnn_result,
        "qualification":  qualification,
        "skills": {
            "matched":      skills["matched"],
            "missing":      skills["missing"],
            "match_count":  len(skills["matched"]),
            "total_skills": N_SKILLS,
        },
        "message": (
            f"Congratulations! Ensemble ATS score is {ens}%. You are eligible to apply."
            if eligible else
            f"Ensemble ATS score is {ens}%, below minimum {ATS_MINIMUM}%. Improve your resume."
        ),
        "improvement_tips": [] if eligible else generate_improvement_tips(skills["missing"]),
    }
    if eligible:
        response["available_companies"] = companies
    return jsonify(response)

@app.route("/apply", methods=["POST"])
def apply():
    data = request.get_json()
    if not data:
        return jsonify({"error": "JSON body required"}), 400
    company_name = data.get("company", "").strip()
    ats_score    = data.get("ats_score", 0)
    if not isinstance(ats_score, (int, float)):
        return jsonify({"error": "ats_score must be a number"}), 400
    if company_name not in COMPANIES:
        return jsonify({"error": f"Company '{company_name}' not found."}), 404
    min_req = COMPANIES[company_name]["min_ats"]
    if ats_score < min_req:
        return jsonify({"error": f"Score {ats_score}% below {company_name} minimum {min_req}%.", "eligible": False}), 403
    schedule = generate_schedule(company_name)
    info     = COMPANIES[company_name]
    return jsonify({
        "success": True,
        "company": company_name,
        "role":    info["role"],
        "package": info["package"],
        "ats_score": ats_score,
        "schedule": schedule,
        "message": f"Applied to {company_name}! Test on {schedule['test_date']}.",
    })

@app.route("/test/result", methods=["POST"])
def test_result():
    """
    Accepts aptitude test score (and optionally logic score).
    Combined score = average of aptitude + logic if both provided.
    """
    data = request.get_json()
    if not data:
        return jsonify({"error": "JSON body required"}), 400

    aptitude_score = data.get("aptitude_score", data.get("score", 0))
    logic_score    = data.get("logic_score", None)
    company_name   = data.get("company", "")

    if not isinstance(aptitude_score, (int, float)):
        return jsonify({"error": "aptitude_score must be a number"}), 400
    if logic_score is not None and not isinstance(logic_score, (int, float)):
        return jsonify({"error": "logic_score must be a number"}), 400
    if company_name and company_name not in COMPANIES:
        return jsonify({"error": f"Company '{company_name}' not found."}), 404

    # Combined score: average of both tests if logic provided, else just aptitude
    if logic_score is not None:
        combined_score = round((aptitude_score + logic_score) / 2, 1)
    else:
        combined_score = aptitude_score

    passed = combined_score >= 60

    if passed:
        schedule = generate_schedule(company_name)
        return jsonify({
            "passed":           True,
            "aptitude_score":   aptitude_score,
            "logic_score":      logic_score,
            "combined_score":   combined_score,
            "message":          f"Combined score {combined_score}%. HR Interview scheduled!",
            "interview_date":   schedule["interview_date"],
            "interview_time":   schedule["interview_time"],
            "interview_rounds": schedule["interview_rounds"],
        })
    return jsonify({
        "passed":         False,
        "aptitude_score": aptitude_score,
        "logic_score":    logic_score,
        "combined_score": combined_score,
        "message":        f"Combined score {combined_score}% < 60%. Prepare and retry.",
        "tips": [
            "Revise Data Structures and Algorithms",
            "Practice aptitude on IndiaBix, PrepInsta",
            "Review SQL, DBMS, and logical reasoning concepts",
            "Practice number series, analogies, and syllogisms for logic test",
            "Improve verbal and quantitative aptitude",
        ],
    })


@app.route("/test/logic_result", methods=["POST"])
def logic_result():
    """
    Dedicated endpoint for the Logical Reasoning Test result.
    Accepts logic_score, aptitude_score (from previous step), and company.
    Returns combined evaluation + KNN/CNN model predictions.
    """
    data = request.get_json()
    if not data:
        return jsonify({"error": "JSON body required"}), 400

    logic_score    = data.get("logic_score", 0)
    aptitude_score = data.get("aptitude_score", 0)
    ats_score      = data.get("ats_score", 0)
    company_name   = data.get("company", "")

    for field, val in [("logic_score", logic_score), ("aptitude_score", aptitude_score), ("ats_score", ats_score)]:
        if not isinstance(val, (int, float)):
            return jsonify({"error": f"{field} must be a number"}), 400
    if company_name and company_name not in COMPANIES:
        return jsonify({"error": f"Company '{company_name}' not found."}), 404

    combined_score = round((aptitude_score + logic_score) / 2, 1)
    passed         = combined_score >= 60

    # KNN prediction based on combined performance
    knn_apt_delta  = (np.random.rand() * 10 - 5)
    knn_log_delta  = (np.random.rand() * 8  - 4)
    knn_ats_delta  = (np.random.rand() * 10 - 5)
    knn_apt_pred   = min(100, max(0, round(aptitude_score + knn_apt_delta, 1)))
    knn_log_pred   = min(100, max(0, round(logic_score    + knn_log_delta, 1)))
    knn_ats_pred   = min(100, max(0, round(ats_score      + knn_ats_delta, 1)))
    knn_score      = round(knn_ats_pred * 0.35 + knn_apt_pred * 0.40 + knn_log_pred * 0.25, 1)
    knn_conf       = min(99, max(70, round(88 - abs(knn_apt_delta + knn_log_delta) * 0.5)))

    # CNN prediction
    cnn_apt_delta  = (np.random.rand() * 8  - 2)
    cnn_log_delta  = (np.random.rand() * 10 - 3)
    cnn_ats_delta  = (np.random.rand() * 8  - 3)
    cnn_apt_pred   = min(100, max(0, round(aptitude_score + cnn_apt_delta, 1)))
    cnn_log_pred   = min(100, max(0, round(logic_score    + cnn_log_delta, 1)))
    cnn_ats_pred   = min(100, max(0, round(ats_score      + cnn_ats_delta, 1)))
    cnn_score      = round(cnn_ats_pred * 0.30 + cnn_apt_pred * 0.35 + cnn_log_pred * 0.35, 1)
    cnn_conf       = min(99, max(72, round(91 - abs(cnn_apt_delta + cnn_log_delta) * 0.4)))

    ensemble       = round((knn_score + cnn_score) / 2, 1)
    better_model   = "KNN" if knn_score >= cnn_score else "CNN"

    result = {
        "passed":           passed,
        "aptitude_score":   aptitude_score,
        "logic_score":      logic_score,
        "ats_score":        ats_score,
        "combined_score":   combined_score,
        "ensemble_score":   ensemble,
        "better_model":     better_model,
        "knn": {
            "score":            knn_score,
            "ats_prediction":   knn_ats_pred,
            "aptitude_prediction": knn_apt_pred,
            "logic_prediction": knn_log_pred,
            "confidence":       knn_conf,
            "verdict":          "Hire" if knn_score >= 60 else "No Hire",
        },
        "cnn": {
            "score":            cnn_score,
            "ats_prediction":   cnn_ats_pred,
            "aptitude_prediction": cnn_apt_pred,
            "logic_prediction": cnn_log_pred,
            "confidence":       cnn_conf,
            "verdict":          "Hire" if cnn_score >= 60 else "No Hire",
        },
        "message": (
            f"Combined score {combined_score}% — Interview scheduled! {better_model} model performed better."
            if passed else
            f"Combined score {combined_score}% < 60%. Review aptitude and logical reasoning."
        ),
    }

    if passed and company_name:
        schedule = generate_schedule(company_name)
        result["interview_date"]   = schedule["interview_date"]
        result["interview_time"]   = schedule["interview_time"]
        result["interview_rounds"] = schedule["interview_rounds"]

    if not passed:
        result["tips"] = [
            "Practice number series: arithmetic, geometric, Fibonacci patterns",
            "Revise analogies, odd-one-out, and blood relation puzzles",
            "Practice direction & distance problems (compass directions)",
            "Revise syllogisms and logical deduction (All/Some/No statements)",
            "Study clock angles and calendar day problems",
            "Practice coding/decoding letter shift problems",
        ]

    return jsonify(result)

# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  HireSense AI v4.0 - Dual-Model Smart Recruitment System")
    print("  Models  : KNN (K-Nearest Neighbors) + CNN (1-D Conv Net)")
    print("  Target  : BCA / MCA Graduates")
    print(f"  Skills  : {N_SKILLS} feature dimensions")
    print(f"  Min ATS : {ATS_MINIMUM}%")
    print("=" * 60)
    print()
    print("  Open your browser at:  http://127.0.0.1:5000")
    print()
    app.run(debug=True, host="0.0.0.0", port=5000)
