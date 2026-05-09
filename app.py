import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, roc_auc_score, classification_report
from sklearn.metrics import RocCurveDisplay
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Détection de Fraude Bancaire — IA",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem; font-weight: 700;
        color: #1F3864; margin-bottom: 0.2rem;
    }
    .subtitle {
        font-size: 1rem; color: #555; margin-bottom: 2rem;
    }
    .fraud-box {
        background: #FDECEA; border-left: 5px solid #E53935;
        padding: 1rem 1.5rem; border-radius: 8px; margin: 1rem 0;
    }
    .legit-box {
        background: #E8F5E9; border-left: 5px solid #43A047;
        padding: 1rem 1.5rem; border-radius: 8px; margin: 1rem 0;
    }
    .info-box {
        background: #E3F2FD; border-left: 5px solid #1E88E5;
        padding: 1rem 1.5rem; border-radius: 8px; margin: 1rem 0;
    }
    .metric-card {
        background: #F8F9FA; border: 1px solid #E0E0E0;
        padding: 1rem; border-radius: 10px; text-align: center;
    }
    .chat-container {
        background: #F5F7FB; border-radius: 12px;
        padding: 1.5rem; margin-top: 1rem;
        border: 1px solid #E0E0E0;
    }
    .user-msg {
        background: #1E88E5; color: white;
        padding: 0.6rem 1rem; border-radius: 18px 18px 4px 18px;
        margin: 0.5rem 0; display: inline-block; max-width: 80%;
    }
    .bot-msg {
        background: #FFFFFF; color: #1a1a1a;
        padding: 0.6rem 1rem; border-radius: 18px 18px 18px 4px;
        margin: 0.5rem 0; display: inline-block; max-width: 80%;
        border: 1px solid #E0E0E0;
    }
    .stProgress .st-bo { background-color: #1F3864; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Session state init
# ─────────────────────────────────────────────
if "model" not in st.session_state:
    st.session_state.model = None
if "model_trained" not in st.session_state:
    st.session_state.model_trained = False
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        {"role": "assistant", "content": "Bonjour ! 👋 Je suis votre assistant fraude bancaire. "
         "Chargez le dataset et analysez une transaction, puis posez-moi vos questions !"}
    ]
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "df" not in st.session_state:
    st.session_state.df = None

# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.markdown('<div class="main-title">🔍 Détection de Fraude Bancaire par IA</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Credit Card Fraud Detection — Modèle KNN · SMOTE · ANOVA Features</div>', unsafe_allow_html=True)
st.divider()

# ─────────────────────────────────────────────
# Sidebar — Dataset & Model
# ─────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")

    st.subheader("📂 Dataset")
    uploaded_file = st.file_uploader(
        "Charger creditcard.csv",
        type=["csv"],
        help="Téléchargez depuis Kaggle : mlg-ulb/creditcardfraud"
    )

    if uploaded_file:
        with st.spinner("Chargement du dataset..."):
            df = pd.read_csv(uploaded_file)
            st.session_state.df = df
        st.success(f"✅ {len(df):,} transactions chargées")
        fraud_count = int(df['Class'].sum())
        st.info(f"🚨 Fraudes : {fraud_count} ({fraud_count/len(df)*100:.3f}%)")

    st.divider()

    st.subheader("🤖 Entraînement du modèle")
    train_btn = st.button("🚀 Entraîner le modèle KNN", use_container_width=True,
                          disabled=(st.session_state.df is None))

    if train_btn and st.session_state.df is not None:
        with st.spinner("Entraînement en cours... (1-2 min)"):
            df = st.session_state.df

            # Feature selection — ANOVA (top 9 features = df1 in notebook)
            features = df.loc[:, :'Amount']
            target = df['Class']
            best_features = SelectKBest(score_func=f_classif, k='all')
            fit = best_features.fit(features, target)
            feature_scores = pd.DataFrame(
                data=fit.scores_,
                index=list(features.columns),
                columns=['ANOVA Score']
            ).sort_values(ascending=False, by='ANOVA Score')

            # df1 — top 9 ANOVA features (as in notebook cell 32)
            top9 = ['V3', 'V4', 'V7', 'V10', 'V11', 'V12', 'V14', 'V16', 'V17']
            df1 = df[top9 + ['Class']].copy()

            f1 = df1.iloc[:, :9].values
            t1 = df1.iloc[:, 9].values

            # SMOTE + RandomUnderSampler (as in notebook)
            over = SMOTE(sampling_strategy=0.5, random_state=42)
            under = RandomUnderSampler(sampling_strategy=0.1, random_state=42)
            pipeline_resample = Pipeline(steps=[('under', under), ('over', over)])
            f1_res, t1_res = pipeline_resample.fit_resample(f1, t1)

            # Train/test split
            x_train, x_test, y_train, y_test = train_test_split(
                f1_res, t1_res, test_size=0.20, random_state=2
            )

            # KNN — exact params from notebook
            knn = KNeighborsClassifier(leaf_size=1, n_neighbors=3, p=1)
            knn.fit(x_train, y_train)

            y_pred = knn.predict(x_test)
            roc = roc_auc_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, output_dict=True)

            st.session_state.model = knn
            st.session_state.top9 = top9
            st.session_state.x_test = x_test
            st.session_state.y_test = y_test
            st.session_state.y_pred = y_pred
            st.session_state.roc = roc
            st.session_state.report = report
            st.session_state.feature_scores = feature_scores
            st.session_state.model_trained = True

        st.success("✅ Modèle entraîné !")
        st.metric("ROC AUC Score", f"{roc:.2%}")
        f1_fraud = report.get('1', {}).get('f1-score', 0)
        st.metric("F1 Score (Fraude)", f"{f1_fraud:.2%}")

    st.divider()
    st.caption("Dataset : [Kaggle — mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)")
    st.caption("GitHub : [manalz555/fraud-detection-ai](https://github.com/manalz555/fraud-detection-ai)")

# ─────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Analyse de transaction",
    "📊 Performances du modèle",
    "📈 Exploration des données",
    "💬 Chatbot IA"
])

# ══════════════════════════════════════════════
# TAB 1 — Transaction Analysis
# ══════════════════════════════════════════════
with tab1:
    st.subheader("Tester une transaction en temps réel")

    col_preset, _ = st.columns([2, 3])
    with col_preset:
        preset = st.selectbox(
            "Charger un exemple :",
            ["Personnalisé", "Transaction normale", "Transaction suspecte", "Fraude connue"]
        )

    presets = {
        "Transaction normale":   dict(V3=0.18, V4=-0.02, V7=0.04, V10=-0.10, V11=1.20, V12=-0.08, V14=-0.09, V16=-0.05, V17=-0.07, Amount=52.0),
        "Transaction suspecte":  dict(V3=-3.2, V4=2.1,  V7=-0.9, V10=-1.8,  V11=-1.5, V12=-1.5,  V14=-2.1,  V16=-1.2,  V17=-1.8,  Amount=1280.0),
        "Fraude connue":         dict(V3=-7.0, V4=4.4,  V7=-5.2, V10=-5.5,  V11=-6.3, V12=-8.5,  V14=-9.6,  V16=-7.8,  V17=-8.2,  Amount=4999.0),
    }

    defaults = presets.get(preset, presets["Transaction normale"])

    st.markdown("#### Paramètres de la transaction")
    col1, col2, col3 = st.columns(3)

    with col1:
        amount = st.number_input("💶 Montant (€)", value=float(defaults["Amount"]), min_value=0.0, step=0.01)
        v3  = st.number_input("V3",  value=float(defaults["V3"]),  step=0.01)
        v4  = st.number_input("V4",  value=float(defaults["V4"]),  step=0.01)
        v7  = st.number_input("V7",  value=float(defaults["V7"]),  step=0.01)
    with col2:
        v10 = st.number_input("V10", value=float(defaults["V10"]), step=0.01)
        v11 = st.number_input("V11", value=float(defaults["V11"]), step=0.01)
        v12 = st.number_input("V12", value=float(defaults["V12"]), step=0.01)
    with col3:
        v14 = st.number_input("V14", value=float(defaults["V14"]), step=0.01)
        v16 = st.number_input("V16", value=float(defaults["V16"]), step=0.01)
        v17 = st.number_input("V17", value=float(defaults["V17"]), step=0.01)

    st.caption("ℹ️ V3–V17 sont des composantes PCA anonymisées. Les valeurs très négatives (< -3) sont souvent associées à la fraude.")

    analyze_btn = st.button("🧠 Analyser la transaction", type="primary", use_container_width=True)

    if analyze_btn:
        if not st.session_state.model_trained:
            st.warning("⚠️ Veuillez d'abord charger le dataset et entraîner le modèle (panneau gauche).")
        else:
            sample = np.array([[v3, v4, v7, v10, v11, v12, v14, v16, v17]])
            model = st.session_state.model
            prediction = model.predict(sample)[0]
            proba = model.predict_proba(sample)[0]
            confidence = proba[int(prediction)] * 100

            st.session_state.last_result = {
                "prediction": prediction,
                "confidence": confidence,
                "proba": proba,
                "values": dict(V3=v3, V4=v4, V7=v7, V10=v10, V11=v11,
                               V12=v12, V14=v14, V16=v16, V17=v17, Amount=amount)
            }

            st.divider()

            if prediction == 1:
                st.markdown(f"""
                <div class="fraud-box">
                    <h3>🚨 TRANSACTION FRAUDULEUSE</h3>
                    <p>Le modèle KNN détecte une fraude avec <strong>{confidence:.1f}%</strong> de confiance.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="legit-box">
                    <h3>✅ TRANSACTION LÉGITIME</h3>
                    <p>Le modèle KNN classe cette transaction comme légitime avec <strong>{confidence:.1f}%</strong> de confiance.</p>
                </div>
                """, unsafe_allow_html=True)

            # Confidence bar
            col_bar1, col_bar2 = st.columns([3, 1])
            with col_bar1:
                st.markdown("**Score de confiance**")
                st.progress(int(confidence))
            with col_bar2:
                st.metric("Confiance", f"{confidence:.1f}%")

            # Explanation
            st.markdown("#### 🔍 Facteurs explicatifs")
            factors_col1, factors_col2 = st.columns(2)
            risk_factors = []
            safe_factors = []

            checks = [
                (v14 < -5, f"V14 = {v14:.2f} → très anormal (fort indicateur fraude)", v14 >= -2, f"V14 = {v14:.2f} → plage normale"),
                (v12 < -4, f"V12 = {v12:.2f} → déviation PCA significative", v12 >= -2, f"V12 = {v12:.2f} → comportement habituel"),
                (v3 < -3,  f"V3 = {v3:.2f}  → comportement atypique", v3 >= -1,  f"V3 = {v3:.2f}  → valeur normale"),
                (v10 < -3, f"V10 = {v10:.2f} → déviation élevée", v10 >= -1, f"V10 = {v10:.2f} → valeur normale"),
                (v7 < -2,  f"V7 = {v7:.2f}  → valeur suspecte", None, None),
                (amount > 1000, f"Montant {amount:.0f}€ → transaction élevée", amount <= 500, f"Montant {amount:.0f}€ → raisonnable"),
            ]
            for risk_cond, risk_txt, safe_cond, safe_txt in checks:
                if risk_cond:
                    risk_factors.append(risk_txt)
                elif safe_cond and safe_txt:
                    safe_factors.append(safe_txt)

            with factors_col1:
                if risk_factors:
                    st.markdown("🔴 **Signaux de risque**")
                    for f in risk_factors:
                        st.markdown(f"- {f}")
                else:
                    st.markdown("🔴 Aucun signal de risque majeur")
            with factors_col2:
                if safe_factors:
                    st.markdown("🟢 **Signaux normaux**")
                    for f in safe_factors:
                        st.markdown(f"- {f}")

            st.info("💡 Rendez-vous dans l'onglet **💬 Chatbot IA** pour obtenir des explications détaillées sur ce résultat !")

# ══════════════════════════════════════════════
# TAB 2 — Model Performance
# ══════════════════════════════════════════════
with tab2:
    st.subheader("Performances du modèle KNN")

    if not st.session_state.model_trained:
        st.markdown('<div class="info-box">ℹ️ Entraînez le modèle depuis le panneau gauche pour voir les performances.</div>', unsafe_allow_html=True)
    else:
        report = st.session_state.report
        roc = st.session_state.roc
        x_test = st.session_state.x_test
        y_test = st.session_state.y_test
        y_pred = st.session_state.y_pred

        # Metrics
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("ROC AUC Score", f"{roc:.2%}")
        c2.metric("F1 Score (Fraude)", f"{report.get('1',{}).get('f1-score',0):.2%}")
        c3.metric("Précision (Fraude)", f"{report.get('1',{}).get('precision',0):.2%}")
        c4.metric("Rappel (Fraude)", f"{report.get('1',{}).get('recall',0):.2%}")

        st.divider()

        col_cm, col_roc = st.columns(2)

        with col_cm:
            st.markdown("**Matrice de confusion**")
            cm = confusion_matrix(y_test, y_pred)
            fig_cm, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                        xticklabels=['Légitime', 'Fraude'],
                        yticklabels=['Légitime', 'Fraude'])
            ax.set_xlabel('Prédit'); ax.set_ylabel('Réel')
            ax.set_title('Matrice de confusion — KNN')
            fig_cm.tight_layout()
            st.pyplot(fig_cm)

        with col_roc:
            st.markdown("**Courbe ROC**")
            fig_roc, ax2 = plt.subplots(figsize=(5, 4))
            RocCurveDisplay.from_predictions(y_test, y_pred, ax=ax2, color='#1F3864')
            ax2.set_title(f'Courbe ROC — KNN (AUC = {roc:.2%})')
            fig_roc.tight_layout()
            st.pyplot(fig_roc)

        st.divider()
        st.markdown("**Comparaison des 5 modèles (résultats du notebook)**")
        results_df = pd.DataFrame({
            "Modèle": ["Logistic Regression", "Support Vector Classifier", "Decision Tree", "Random Forest", "K-Nearest Neighbors ⭐"],
            "Cross Validation": ["98.45%", "98.32%", "97.13%", "98.20%", "99.54%"],
            "ROC AUC Score":    ["94.69%", "94.40%", "93.69%", "94.06%", "98.47%"],
            "F1 Score (Fraude)":["94%",    "94%",    "93%",    "94%",    "97%"],
        })
        st.dataframe(results_df, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════
# TAB 3 — Data Exploration
# ══════════════════════════════════════════════
with tab3:
    st.subheader("Exploration du dataset")

    if st.session_state.df is None:
        st.markdown('<div class="info-box">ℹ️ Chargez le dataset depuis le panneau gauche pour explorer les données.</div>', unsafe_allow_html=True)
    else:
        df = st.session_state.df

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total transactions", f"{len(df):,}")
        c2.metric("Fraudes", f"{int(df['Class'].sum()):,}")
        c3.metric("Taux de fraude", f"{df['Class'].mean()*100:.3f}%")
        c4.metric("Features PCA", "28 (V1–V28)")

        st.divider()

        col_pie, col_amt = st.columns(2)

        with col_pie:
            st.markdown("**Distribution des classes**")
            fraud_n = int(df['Class'].sum())
            legit_n = len(df) - fraud_n
            fig_pie, ax = plt.subplots(figsize=(5, 4))
            ax.pie([legit_n, fraud_n],
                   labels=['Légitime', 'Fraude'],
                   autopct='%1.2f%%',
                   colors=['#1F3864', '#E53935'],
                   startangle=90,
                   wedgeprops={'edgecolor': 'white', 'linewidth': 2})
            ax.set_title('Distribution Fraude vs Légitime')
            fig_pie.tight_layout()
            st.pyplot(fig_pie)

        with col_amt:
            st.markdown("**Distribution du montant par classe**")
            fig_amt, ax = plt.subplots(figsize=(5, 4))
            df[df['Class']==0]['Amount'].clip(upper=500).hist(ax=ax, bins=40, alpha=0.7, color='#1F3864', label='Légitime')
            df[df['Class']==1]['Amount'].clip(upper=500).hist(ax=ax, bins=40, alpha=0.7, color='#E53935', label='Fraude')
            ax.set_xlabel('Montant (€)'); ax.set_ylabel('Fréquence')
            ax.set_title('Montant des transactions')
            ax.legend()
            fig_amt.tight_layout()
            st.pyplot(fig_amt)

        if st.session_state.model_trained and hasattr(st.session_state, 'feature_scores'):
            st.divider()
            st.markdown("**Score ANOVA des features (sélection utilisée par le modèle)**")
            fs = st.session_state.feature_scores.head(15)
            fig_fs, ax = plt.subplots(figsize=(8, 4))
            ax.barh(fs.index[::-1], fs['ANOVA Score'][::-1], color='#1F3864')
            ax.set_xlabel('Score ANOVA (F-test)')
            ax.set_title('Top 15 features par score ANOVA')
            fig_fs.tight_layout()
            st.pyplot(fig_fs)

# ══════════════════════════════════════════════
# TAB 4 — Chatbot IA
# ══════════════════════════════════════════════
with tab4:
    st.subheader("💬 Chatbot explicatif — Assistant IA")
    st.caption("Posez vos questions sur le modèle, les résultats, SMOTE, KNN, les features PCA…")

    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    # Quick questions
    st.markdown("**Questions rapides :**")
    quick_cols = st.columns(4)
    quick_questions = [
        "Pourquoi ce résultat ?",
        "Comment fonctionne KNN ?",
        "Qu'est-ce que SMOTE ?",
        "Que signifient V14 et V12 ?",
    ]
    quick_triggers = [
        "Explique le dernier résultat d'analyse de transaction en détail.",
        "Comment fonctionne le modèle K-Nearest Neighbors (KNN) pour détecter la fraude ?",
        "Qu'est-ce que SMOTE et pourquoi l'utilise-t-on dans ce projet ?",
        "Que signifient les features V14 et V12 dans la détection de fraude bancaire ?",
    ]
    for i, (col, q, trigger) in enumerate(zip(quick_cols, quick_questions, quick_triggers)):
        with col:
            if st.button(q, key=f"quick_{i}", use_container_width=True):
                st.session_state.chat_history.append({"role": "user", "content": trigger})
                st.rerun()

    # Chat input
    user_input = st.chat_input("Posez votre question…")

    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})

        # Build context from last result
        result_context = ""
        if st.session_state.last_result:
            r = st.session_state.last_result
            verdict = "FRAUDE" if r["prediction"] == 1 else "LÉGITIME"
            result_context = f"""
Dernière transaction analysée :
- Verdict : {verdict}
- Confiance : {r['confidence']:.1f}%
- Valeurs : {r['values']}
"""
        model_context = ""
        if st.session_state.model_trained:
            model_context = f"""
Modèle entraîné :
- ROC AUC : {st.session_state.roc:.2%}
- F1 Score (fraude) : {st.session_state.report.get('1',{}).get('f1-score',0):.2%}
"""

        system_prompt = f"""Tu es un assistant expert en détection de fraude bancaire par Machine Learning.
Tu aides les étudiants et professionnels à comprendre le fonctionnement d'un système de détection 
de fraude utilisant le modèle K-Nearest Neighbors (KNN).

Contexte du projet :
- Dataset : Kaggle Credit Card Fraud Detection (284 807 transactions, 492 fraudes, 0.172%)
- Pipeline : SMOTE + RandomUnderSampler → KNN (leaf_size=1, n_neighbors=3, p=1)
- Sélection de features : ANOVA F-test (top 9 : V3, V4, V7, V10, V11, V12, V14, V16, V17)
- Performances KNN : Cross Validation 99.54%, ROC AUC 98.47%, F1 Score 97%
- Les features V1-V28 sont des composantes PCA anonymisées pour protéger la confidentialité
- V14 et V12 ont la plus forte corrélation avec la fraude
{result_context}
{model_context}

Réponds en français, de façon claire et pédagogique. Explique les concepts techniques simplement.
Sois précis, concret, et utilise des exemples quand c'est utile. Maximum 5-6 phrases par réponse."""

        messages_for_api = []
        for m in st.session_state.chat_history:
            messages_for_api.append({"role": m["role"], "content": m["content"]})

        try:
            import anthropic
            client = anthropic.Anthropic()
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=1000,
                system=system_prompt,
                messages=messages_for_api
            )
            reply = response.content[0].text
        except Exception as e:
            reply = (
                f"Je ne peux pas me connecter à l'API Claude en ce moment ({str(e)[:60]}…). "
                "Vérifiez que la variable d'environnement ANTHROPIC_API_KEY est configurée dans "
                "les secrets Streamlit Cloud."
            )

        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        st.rerun()
