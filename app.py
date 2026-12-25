import io
import sqlite3
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

st.set_page_config(page_title="CampusIQ | University Intelligence", page_icon="🎓", layout="wide", initial_sidebar_state="expanded")

DB_PATH = Path("campusiq.db")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif}
[data-testid="stAppViewContainer"] {background:#f5f7fb}
[data-testid="stSidebar"] {background:#101b35}
[data-testid="stSidebar"] * {color:#edf2ff}
h1,h2,h3 {font-family:'Manrope',sans-serif; color:#14213d}
.hero {background:linear-gradient(115deg,#14213d,#253f70);padding:26px 30px;border-radius:18px;color:white;margin-bottom:22px}
.hero h1 {color:white;margin:0;font-size:30px}.hero p {color:#d8e3fa;margin:7px 0 0}
.metric {background:white;border:1px solid #e7ebf2;border-radius:15px;padding:17px 18px;box-shadow:0 4px 18px rgba(20,33,61,.04)}
.metric-label {font-size:12px;color:#68758b;font-weight:700;text-transform:uppercase;letter-spacing:.07em}
.metric-value {font-family:'Manrope';font-size:28px;font-weight:800;color:#14213d;margin-top:4px}
.metric-note {font-size:12px;color:#78869c;margin-top:3px}
.section-kicker {color:#4263a5;font-weight:700;font-size:11px;letter-spacing:.12em;text-transform:uppercase}
div[data-testid="stMetric"] {background:white;padding:14px 16px;border:1px solid #e7ebf2;border-radius:14px}
.stButton>button {border-radius:9px;font-weight:600}
</style>
""", unsafe_allow_html=True)

def connect():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("""CREATE TABLE IF NOT EXISTS students (
        student_id TEXT PRIMARY KEY, full_name TEXT NOT NULL, department TEXT NOT NULL,
        semester INTEGER NOT NULL, attendance REAL NOT NULL, average_marks REAL NOT NULL,
        assignments REAL NOT NULL, absences INTEGER NOT NULL, email TEXT, updated_at TEXT NOT NULL
    )""")
    conn.commit()
    return conn

conn = connect()

def seed_demo():
    count = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    if count:
        return
    rng = np.random.default_rng(42)
    departments = ["Computer Science", "Software Engineering", "Information Technology", "Data Science", "Electrical Engineering"]
    names = ["Ayesha Khan","Muhammad Ali","Fatima Noor","Ahmed Raza","Hira Malik","Usman Tariq","Zainab Shah","Hamza Iqbal","Maryam Asif","Bilal Ahmed","Sara Hussain","Daniyal Sheikh","Laiba Javed","Omar Farooq","Maham Khalid"]
    rows = []
    for i in range(1, 81):
        attendance = float(np.clip(rng.normal(79, 13), 35, 100))
        marks = float(np.clip(rng.normal(69 + (attendance-75)*.22, 15), 18, 99))
        assignments = float(np.clip(rng.normal(75, 17), 10, 100))
        absences = int(np.clip(rng.poisson(max(1, (100-attendance)/9)), 0, 35))
        name = names[(i-1) % len(names)] + (f" {((i-1)//len(names))+1}" if i > len(names) else "")
        rows.append((f"CIQ-{i:04d}", name, departments[(i-1)%len(departments)], int(rng.integers(1,9)),
                     round(attendance,1), round(marks,1), round(assignments,1), absences,
                     f"student{i:03d}@campusiq.edu", datetime.now().isoformat(timespec="seconds")))
    conn.executemany("INSERT INTO students VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
    conn.commit()

seed_demo()

def load_data():
    return pd.read_sql_query("SELECT * FROM students ORDER BY student_id", conn)

def risk_model():
    rng = np.random.default_rng(7)
    n = 1800
    attendance = rng.uniform(30, 100, n)
    marks = rng.uniform(15, 100, n)
    assignments = rng.uniform(10, 100, n)
    absences = rng.integers(0, 35, n)
    score = (0.045*(70-attendance) + 0.055*(55-marks) + 0.025*(60-assignments) + 0.055*absences)
    probability = 1/(1+np.exp(-score))
    labels = (rng.random(n) < probability).astype(int)
    X = pd.DataFrame({"attendance":attendance,"average_marks":marks,"assignments":assignments,"absences":absences})
    X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=.2, random_state=11, stratify=labels)
    model = RandomForestClassifier(n_estimators=140, max_depth=7, min_samples_leaf=4, class_weight="balanced", random_state=11)
    model.fit(X_train, y_train)
    return model, accuracy_score(y_test, model.predict(X_test))

@st.cache_resource
def get_model():
    return risk_model()

model, model_accuracy = get_model()

def add_risk(df):
    if df.empty:
        df["risk_probability"] = pd.Series(dtype=float)
        df["risk_level"] = pd.Series(dtype=str)
        return df
    features = df[["attendance","average_marks","assignments","absences"]]
    probs = model.predict_proba(features)[:,1]
    df = df.copy()
    df["risk_probability"] = probs
    df["risk_level"] = pd.cut(probs, bins=[-0.001,.35,.65,1.001], labels=["Low","Medium","High"])
    return df

def metric(label, value, note):
    st.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

def make_excel(df):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Student Analytics")
        df.groupby("department").agg(students=("student_id","count"), avg_marks=("average_marks","mean"), avg_attendance=("attendance","mean")).round(2).to_excel(writer, sheet_name="Department Summary")
    return output.getvalue()

def make_pdf(df):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet
    output = io.BytesIO()
    doc = SimpleDocTemplate(output, pagesize=landscape(A4), rightMargin=28, leftMargin=28, topMargin=28, bottomMargin=28)
    styles = getSampleStyleSheet()
    story = [Paragraph("CampusIQ — Academic Performance Report", styles["Title"]),
             Paragraph(f"Generated {datetime.now().strftime('%d %b %Y, %H:%M')} | Records: {len(df)}", styles["Normal"]), Spacer(1,16)]
    cols = ["Student ID","Name","Department","Semester","Attendance","Marks","Risk"]
    data = [cols]
    for _, row in df.head(32).iterrows():
        data.append([str(row["student_id"]),str(row["full_name"])[:22],str(row["department"])[:22],str(row["semester"]),
                     f'{row["attendance"]:.1f}%',f'{row["average_marks"]:.1f}',str(row["risk_level"])])
    table = Table(data, repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#203b68")),("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("GRID",(0,0),(-1,-1),.35,colors.HexColor("#dce3ee")),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f2f5fa")]),
        ("FONTSIZE",(0,0),(-1,-1),8),("PADDING",(0,0),(-1,-1),6)]))
    story.append(table)
    doc.build(story)
    return output.getvalue()

df = add_risk(load_data())
st.sidebar.markdown("## 🎓 CampusIQ")
st.sidebar.caption("UNIVERSITY INTELLIGENCE PLATFORM")
page = st.sidebar.radio("WORKSPACE", ["Executive Overview","Student Directory","Risk Intelligence","Academic Analytics","Reports & Export"])
st.sidebar.divider()
st.sidebar.markdown("**DEMO ENVIRONMENT**")
st.sidebar.caption("Sample records are fictional. Data is stored in the app's local SQLite database.")
st.sidebar.caption(f"Last refreshed: {datetime.now().strftime('%d %b %Y, %H:%M')}")

st.markdown('<div class="hero"><div class="section-kicker" style="color:#9db9f1">UNIVERSITY PERFORMANCE • DATA INTELLIGENCE</div><h1>CampusIQ</h1><p>Turn student data into clear academic decisions.</p></div>', unsafe_allow_html=True)

if page == "Executive Overview":
    st.subheader("Executive overview")
    st.caption("A live snapshot of academic performance across the institution.")
    total = len(df)
    avg_marks = df["average_marks"].mean() if total else 0
    avg_att = df["attendance"].mean() if total else 0
    high = int((df["risk_level"]=="High").sum()) if total else 0
    c = st.columns(4)
    with c[0]: metric("Enrolled students", f"{total:,}", "Active student records")
    with c[1]: metric("Average marks", f"{avg_marks:.1f}%", "Across all recorded students")
    with c[2]: metric("Average attendance", f"{avg_att:.1f}%", "Institution-wide attendance")
    with c[3]: metric("High-risk students", f"{high}", "Require timely academic support")
    st.write("")
    left,right = st.columns([1.35,1])
    with left:
        st.markdown("### Department performance")
        dept = df.groupby("department",as_index=False).agg(Students=("student_id","count"),Average_Marks=("average_marks","mean")).round(1)
        fig = px.bar(dept,x="department",y="Average_Marks",color="Average_Marks",text="Average_Marks",
                     color_continuous_scale=["#c7d8f4","#315b9a"],labels={"department":"","Average_Marks":"Average marks (%)"})
        fig.update_traces(texttemplate="%{text:.1f}%",textposition="outside")
        fig.update_layout(height=340,showlegend=False,coloraxis_showscale=False,margin=dict(l=10,r=10,t=20,b=10),yaxis_range=[0,110])
        st.plotly_chart(fig,use_container_width=True)
    with right:
        st.markdown("### Risk distribution")
        risk_counts = df["risk_level"].value_counts().reindex(["Low","Medium","High"],fill_value=0).rename_axis("Risk").reset_index(name="Students")
        fig = px.pie(risk_counts,names="Risk",values="Students",hole=.62,color="Risk",color_discrete_map={"Low":"#35a779","Medium":"#e9ad45","High":"#d85c67"})
        fig.update_layout(height=340,margin=dict(l=5,r=5,t=20,b=5),legend_title_text="")
        st.plotly_chart(fig,use_container_width=True)
    st.markdown("### Students needing attention")
    attention = df[df["risk_level"]=="High"].sort_values("risk_probability",ascending=False)
    if attention.empty: st.success("No high-risk students in the current dataset.")
    else:
        st.dataframe(attention[["student_id","full_name","department","attendance","average_marks","risk_probability"]].head(8).rename(columns={"risk_probability":"Risk probability"}),use_container_width=True,hide_index=True)

elif page == "Student Directory":
    st.subheader("Student directory")
    st.caption("Manage student records and maintain a consistent academic data register.")
    with st.expander("＋ Add a student record",expanded=False):
        with st.form("add_student",clear_on_submit=True):
            a,b = st.columns(2)
            sid = a.text_input("Student ID",placeholder="e.g. CIQ-0081")
            name = b.text_input("Full name")
            dept = a.selectbox("Department",["Computer Science","Software Engineering","Information Technology","Data Science","Electrical Engineering"])
            sem = b.selectbox("Semester",list(range(1,9)))
            attendance = a.number_input("Attendance (%)",0.0,100.0,75.0,step=1.0)
            marks = b.number_input("Average marks (%)",0.0,100.0,65.0,step=1.0)
            assignments = a.number_input("Assignment completion (%)",0.0,100.0,70.0,step=1.0)
            absences = b.number_input("Absence count",0,100,3)
            email = st.text_input("Email (optional)")
            submitted = st.form_submit_button("Save student",type="primary")
            if submitted:
                if not sid.strip() or not name.strip():
                    st.error("Student ID and full name are required.")
                else:
                    try:
                        conn.execute("INSERT INTO students VALUES (?,?,?,?,?,?,?,?,?,?)",(sid.strip().upper(),name.strip(),dept,sem,attendance,marks,assignments,absences,email.strip(),datetime.now().isoformat(timespec="seconds")))
                        conn.commit()
                        st.success("Student record added.")
                        st.rerun()
                    except sqlite3.IntegrityError:
                        st.error("That Student ID already exists.")
    search = st.text_input("Search by name, ID, or email")
    department = st.multiselect("Filter departments",sorted(df["department"].unique()))
    view = df.copy()
    if search:
        view = view[view.astype(str).apply(lambda col: col.str.contains(search,case=False,na=False)).any(axis=1)]
    if department: view = view[view["department"].isin(department)]
    st.caption(f"Showing {len(view)} of {len(df)} records")
    st.dataframe(view[["student_id","full_name","department","semester","attendance","average_marks","assignments","absences","risk_level"]],use_container_width=True,hide_index=True)
    st.markdown("### Update or remove a record")
    if not df.empty:
        selected = st.selectbox("Choose student",df["student_id"].tolist(),format_func=lambda x: f"{x} — {df.loc[df.student_id==x,'full_name'].iloc[0]}")
        record = df[df.student_id==selected].iloc[0]
        with st.form("edit_student"):
            x,y = st.columns(2)
            ename = x.text_input("Full name",str(record.full_name))
            edep = y.selectbox("Department",["Computer Science","Software Engineering","Information Technology","Data Science","Electrical Engineering"],index=["Computer Science","Software Engineering","Information Technology","Data Science","Electrical Engineering"].index(record.department))
            esem = x.selectbox("Semester",list(range(1,9)),index=int(record.semester)-1)
            eatt = y.number_input("Attendance (%)",0.0,100.0,float(record.attendance))
            emarks = x.number_input("Average marks (%)",0.0,100.0,float(record.average_marks))
            easg = y.number_input("Assignment completion (%)",0.0,100.0,float(record.assignments))
            eabs = x.number_input("Absence count",0,100,int(record.absences))
            eemail = y.text_input("Email",str(record.email or ""))
            save = st.form_submit_button("Update record",type="primary")
            if save:
                conn.execute("UPDATE students SET full_name=?,department=?,semester=?,attendance=?,average_marks=?,assignments=?,absences=?,email=?,updated_at=? WHERE student_id=?",
                    (ename,edep,esem,eatt,emarks,easg,eabs,eemail,datetime.now().isoformat(timespec="seconds"),selected))
                conn.commit(); st.success("Record updated."); st.rerun()
        if st.button("Delete selected student",type="secondary"):
            conn.execute("DELETE FROM students WHERE student_id=?",(selected,)); conn.commit(); st.warning("Student record deleted."); st.rerun()

elif page == "Risk Intelligence":
    st.subheader("Academic risk intelligence")
    st.caption("A machine-learning model estimates academic-risk probability from attendance, marks, assignment completion, and absences.")
    st.info(f"Model: Random Forest classifier • Holdout accuracy on generated training data: {model_accuracy:.0%}. This is an educational demonstration, not a validated institutional prediction system.")
    counts = df["risk_level"].value_counts().reindex(["High","Medium","Low"],fill_value=0)
    cols = st.columns(3)
    for col,label in zip(cols,["High","Medium","Low"]):
        with col: metric(f"{label} risk",int(counts[label]),"Students in this risk band")
    fig = px.histogram(df,x="risk_probability",color="risk_level",nbins=18,barmode="overlay",opacity=.78,
        color_discrete_map={"Low":"#35a779","Medium":"#e9ad45","High":"#d85c67"},labels={"risk_probability":"Predicted risk probability","risk_level":"Risk band"})
    fig.update_layout(height=300,margin=dict(l=10,r=10,t=20,b=10))
    st.plotly_chart(fig,use_container_width=True)
    threshold = st.slider("Show students with risk probability above",0,100,55,5)
    flagged = df[df["risk_probability"]>=threshold/100].sort_values("risk_probability",ascending=False)
    st.markdown(f"### Flagged students ({len(flagged)})")
    st.dataframe(flagged[["student_id","full_name","department","attendance","average_marks","assignments","absences","risk_probability","risk_level"]],use_container_width=True,hide_index=True)
    st.caption("Risk bands: Low below 35%, Medium 35–65%, High above 65%. Predictions should support—not replace—human review.")

elif page == "Academic Analytics":
    st.subheader("Academic analytics")
    st.caption("Explore the relationship between attendance, assessment performance, and departments.")
    one,two = st.columns(2)
    with one:
        fig = px.scatter(df,x="attendance",y="average_marks",color="department",size="assignments",hover_name="full_name",
                         hover_data=["student_id","semester","risk_level"],labels={"attendance":"Attendance (%)","average_marks":"Average marks (%)","assignments":"Assignment completion"})
        fig.update_layout(height=390,margin=dict(l=5,r=5,t=20,b=5))
        st.plotly_chart(fig,use_container_width=True)
    with two:
        sem = df.groupby("semester",as_index=False).agg(Average_Marks=("average_marks","mean"),Average_Attendance=("attendance","mean")).round(1)
        fig = px.line(sem,x="semester",y=["Average_Marks","Average_Attendance"],markers=True,
                      labels={"value":"Percentage","semester":"Semester","variable":"Measure"})
        fig.update_layout(height=390,margin=dict(l=5,r=5,t=20,b=5),legend_title_text="")
        st.plotly_chart(fig,use_container_width=True)
    st.markdown("### Department scorecard")
    scorecard = df.groupby("department",as_index=False).agg(Students=("student_id","count"),Mean_Marks=("average_marks","mean"),Mean_Attendance=("attendance","mean"),Mean_Assignments=("assignments","mean")).round(1)
    st.dataframe(scorecard,use_container_width=True,hide_index=True)
    st.markdown("### Performance distribution")
    fig = px.box(df,x="department",y="average_marks",color="department",points="outliers",labels={"department":"","average_marks":"Marks (%)"})
    fig.update_layout(height=350,showlegend=False,margin=dict(l=5,r=5,t=15,b=5))
    st.plotly_chart(fig,use_container_width=True)

elif page == "Reports & Export":
    st.subheader("Reports & export center")
    st.caption("Download a point-in-time snapshot of the current student dataset and analytics.")
    st.write(f"**Report generated:** {datetime.now().strftime('%d %B %Y, %H:%M')}  ")
    st.write(f"**Records included:** {len(df)}")
    st.write(f"**High-risk students:** {(df.risk_level=='High').sum()}")
    st.dataframe(df[["student_id","full_name","department","semester","attendance","average_marks","risk_level"]].head(12),use_container_width=True,hide_index=True)
    a,b,c = st.columns(3)
    with a:
        st.download_button("Download CSV",df.to_csv(index=False).encode("utf-8"),"campusiq_student_report.csv","text/csv",use_container_width=True)
    with b:
        st.download_button("Download Excel",make_excel(df),"campusiq_analytics.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",use_container_width=True)
    with c:
        st.download_button("Download PDF",make_pdf(df),"campusiq_academic_report.pdf","application/pdf",use_container_width=True)
    st.caption("PDF report includes the first 32 student records. CSV and Excel exports include the full current dataset.")

st.divider()
st.caption("CampusIQ • Academic decision support prototype • Built with Python, Streamlit, SQLite, Plotly and scikit-learn")
