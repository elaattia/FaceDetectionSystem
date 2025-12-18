import streamlit as st
import cv2
import numpy as np
from PIL import Image
import sys
import os
from datetime import datetime
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'backend'))

from face_mask_detector import (
    FacePreprocessing,
    FaceMaskFeatureExtractor,
    FaceMaskDetectionSystem
)

from emotion_detector import (
    EmotionPreprocessing,
    EmotionFeatureExtractor,
    EmotionDetectionSystem
)


st.set_page_config(
    page_title="Détection Masques & Émotions",
    page_icon="😷",
    layout="wide"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding: 20px;
    }
    .result-box {
        padding: 30px;
        border-radius: 15px;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
        margin: 20px 0;
    }
    .mask {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
    }
    .no-mask {
        background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%);
        color: white;
    }
    .combined-result {
        background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)


if 'mask_system' not in st.session_state:
    st.session_state.mask_system = None
if 'emotion_system' not in st.session_state:
    st.session_state.emotion_system = None
if 'mask_loaded' not in st.session_state:
    st.session_state.mask_loaded = False
if 'emotion_loaded' not in st.session_state:
    st.session_state.emotion_loaded = False
if 'history' not in st.session_state:
    st.session_state.history = []


@st.cache_resource
def load_mask_models():
    """Charge modèles masques"""
    try:
        system = FaceMaskDetectionSystem()
        system.load_models('models/face_mask_model.pkl')
        return system, True
    except Exception as e:
        print(f"Erreur chargement masques: {e}")
        return None, False

@st.cache_resource
def load_emotion_models():
    """Charge modèles émotions"""
    try:
        system = EmotionDetectionSystem()
        system.load_models('models/emotion_model.pkl')
        return system, True
    except Exception as e:
        print(f"Erreur chargement émotions: {e}")
        return None, False

def analyze_complete_image(image_path, mask_system, emotion_system):
    """
    NOUVELLE FONCTION: Analyse masque ET émotion sur une même image
    """
    results = {
        'mask': None,
        'emotion': None,
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    if mask_system:
        try:
            mask_predictions = mask_system.predict_image(image_path)
            votes = [p['prediction'] for p in mask_predictions.values()]
            final_mask = max(set(votes), key=votes.count)
            avg_conf = np.mean([p['confidence'] for p in mask_predictions.values() if p['confidence']])
            
            results['mask'] = {
                'result': final_mask,
                'confidence': avg_conf,
                'predictions': mask_predictions
            }
        except Exception as e:
            print(f"Erreur masque: {e}")
    
    if emotion_system:
        try:
            emotion_predictions = emotion_system.predict_emotion(image_path)
            votes = [p['emotion'] for p in emotion_predictions.values()]
            final_emotion = max(set(votes), key=votes.count)
            
            final_emoji = '😐'
            avg_conf_emotion = 0
            for pred in emotion_predictions.values():
                if pred['emotion'] == final_emotion:
                    final_emoji = pred['emoji']
                    if pred['confidence']:
                        avg_conf_emotion = pred['confidence']
                    break
            
            results['emotion'] = {
                'emotion': final_emotion,
                'emoji': final_emoji,
                'confidence': avg_conf_emotion,
                'predictions': emotion_predictions
            }
        except Exception as e:
            print(f"Erreur émotion: {e}")
    
    return results

if not st.session_state.mask_loaded:
    system, success = load_mask_models()
    if success:
        st.session_state.mask_system = system
        st.session_state.mask_loaded = True

if not st.session_state.emotion_loaded:
    system, success = load_emotion_models()
    if success:
        st.session_state.emotion_system = system
        st.session_state.emotion_loaded = True


st.markdown('<h1 class="main-header">😷 Détection de Masques & Émotions Faciales</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #6B7280;">Analyse complète : masque + émotion sur la même image</p>', unsafe_allow_html=True)


col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric("😷 Masques", "Activé" if st.session_state.mask_loaded else "Inactif")
with col2:
    st.metric("😊 Émotions", "Activé" if st.session_state.emotion_loaded else "Inactif")
with col3:
    st.metric("🎯 Précision Masques", "~92%")
with col4:
    st.metric("🎯 Précision Émotions", "~65%")
with col5:
    st.metric("📊 Analyses", len(st.session_state.history))

st.markdown("---")


with st.sidebar:
    st.title("⚙️ Configuration")
    
    st.subheader("📦 État des Modèles")
    
    if st.session_state.mask_loaded:
        st.success("✅ Masques: Prêt")
    else:
        st.error("❌ Masques: Non chargé")
        if st.button("Charger Modèle Masques"):
            system, success = load_mask_models()
            if success:
                st.session_state.mask_system = system
                st.session_state.mask_loaded = True
                st.rerun()
    
    if st.session_state.emotion_loaded:
        st.success("✅ Émotions: Prêt")
    else:
        st.error("❌ Émotions: Non chargé")
        if st.button("Charger Modèle Émotions"):
            system, success = load_emotion_models()
            if success:
                st.session_state.emotion_system = system
                st.session_state.emotion_loaded = True
                st.rerun()
    
    st.markdown("---")
    
    st.subheader("ℹ️ À propos")
    st.info("""
    **Fonctionnalités:**
    - Détection simultanée masque + émotion
    - Analyse complète d'une image
    - Reconnaissance de 7 émotions
    - Historique des analyses
    - Visualisation des performances
    
    **Émotions détectées:**
    😠 Angry | 🤢 Disgust | 😨 Fear
    😊 Happy | 😢 Sad | 😲 Surprise
    😐 Neutral
    
    **Note:** L'émotion peut être moins précise avec un masque.
    """)


tab1, tab2, tab3 = st.tabs(["🔍 Analyse Complète", "📊 Historique", "📈 Performances des Modèles"])


with tab1:
    st.header("🔍 Analyse Complète : Masque + Émotion")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "📤 Uploadez une photo de visage",
            type=['jpg', 'jpeg', 'png'],
            key='complete_upload'
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Photo uploadée", width=400)
            
            if st.button("🚀 Analyser (Masque + Émotion)", type="primary", use_container_width=True):
                if not st.session_state.mask_loaded and not st.session_state.emotion_loaded:
                    st.error("❌ Aucun modèle chargé!")
                else:
                    with st.spinner("🔄 Analyse en cours..."):
                        try:
                            temp_path = "temp_analysis.jpg"
                            image.save(temp_path)
                            
                            results = analyze_complete_image(
                                temp_path,
                                st.session_state.mask_system if st.session_state.mask_loaded else None,
                                st.session_state.emotion_system if st.session_state.emotion_loaded else None
                            )
                            
                            st.session_state.history.append(results)
                            st.session_state.current_result = results
                            
                            
                            os.remove(temp_path)
                            
                            st.success("✅ Analyse terminée!")
                            st.rerun()
                        
                        except Exception as e:
                            st.error(f"❌ Erreur: {e}")
    
    with col2:
        if 'current_result' in st.session_state:
            result = st.session_state.current_result
            
            if result['mask']:
                mask_data = result['mask']
                
                if mask_data['result'] == 'with_mask':
                    st.markdown(f'''
                    <div class="result-box mask">
                        ✅ MASQUE DÉTECTÉ<br>
                        <span style="font-size: 3rem;">😷</span><br>
                        <span style="font-size: 1.5rem;">{mask_data['confidence']:.1f}% confiance</span>
                    </div>
                    ''', unsafe_allow_html=True)
                else:
                    st.markdown(f'''
                    <div class="result-box no-mask">
                        ⚠️ SANS MASQUE<br>
                        <span style="font-size: 3rem;">😊</span><br>
                        <span style="font-size: 1.5rem;">{mask_data['confidence']:.1f}% confiance</span>
                    </div>
                    ''', unsafe_allow_html=True)
            
            if result['emotion']:
                emotion_data = result['emotion']
                
                emotion_colors = {
                    'happy': 'background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);',
                    'sad': 'background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);',
                    'angry': 'background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);',
                    'surprise': 'background: linear-gradient(135deg, #30cfd0 0%, #330867 100%);',
                    'fear': 'background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);',
                    'disgust': 'background: linear-gradient(135deg, #abdcff 0%, #0396ff 100%);',
                    'neutral': 'background: linear-gradient(135deg, #e0c3fc 0%, #8ec5fc 100%);'
                }
                
                color = emotion_colors.get(emotion_data['emotion'], 'background: #ccc;')
                
                st.markdown(f'''
                <div class="result-box" style="{color}">
                    ÉMOTION DÉTECTÉE<br>
                    <span style="font-size: 4rem;">{emotion_data['emoji']}</span><br>
                    <span style="font-size: 2rem;">{emotion_data['emotion'].upper()}</span><br>
                    <span style="font-size: 1.2rem;">{emotion_data['confidence']:.1f}% confiance</span>
                </div>
                ''', unsafe_allow_html=True)
            
            st.markdown("---")
            st.subheader("🤖 Détails de l'analyse")
            
            if result['mask']:
                with st.expander("😷 Détection Masque", expanded=True):
                    for model_name, pred in result['mask']['predictions'].items():
                        col_a, col_b, col_c = st.columns([2, 2, 1])
                        with col_a:
                            st.write(f"**{model_name}**")
                        with col_b:
                            emoji = "😷" if pred['prediction'] == 'with_mask' else "😊"
                            st.write(f"{emoji} *{pred['prediction'].replace('_', ' ').title()}*")
                        with col_c:
                            st.write(f"`{pred['confidence']:.1f}%`")
            
            if result['emotion']:
                with st.expander("😊 Détection Émotion", expanded=True):
                    for model_name, pred in result['emotion']['predictions'].items():
                        col_a, col_b, col_c = st.columns([2, 2, 1])
                        with col_a:
                            st.write(f"**{model_name}**")
                        with col_b:
                            st.write(f"{pred['emoji']} *{pred['emotion'].title()}*")
                        with col_c:
                            st.write(f"`{pred['confidence']:.1f}%`")


with tab2:
    st.header("📊 Historique des Analyses")
    
    if st.session_state.history:
        for idx, record in enumerate(reversed(st.session_state.history)):
            with st.expander(f"Analyse #{len(st.session_state.history) - idx} - {record['timestamp']}", expanded=(idx==0)):
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if record['mask']:
                        mask_data = record['mask']
                        emoji = "😷" if mask_data['result'] == 'with_mask' else "😊"
                        st.write(f"**Masque:** {emoji} {mask_data['result'].replace('_', ' ').title()}")
                        st.write(f"**Confiance:** {mask_data['confidence']:.1f}%")
                    else:
                        st.write("**Masque:** Non analysé")
                
                with col2:
                    if record['emotion']:
                        emotion_data = record['emotion']
                        st.write(f"**Émotion:** {emotion_data['emoji']} {emotion_data['emotion'].title()}")
                        st.write(f"**Confiance:** {emotion_data['confidence']:.1f}%")
                    else:
                        st.write("**Émotion:** Non analysée")
    else:
        st.info("ℹ️ Aucune analyse pour le moment")
    
    if st.session_state.history:
        if st.button("🗑️ Effacer l'historique", type="secondary"):
            st.session_state.history = []
            if 'current_result' in st.session_state:
                del st.session_state.current_result
            st.rerun()


with tab3:
    st.header("📈 Performances des Modèles")
    
    st.markdown("""
    Cette section affiche les matrices de confusion des modèles entraînés.
    Ces graphiques montrent la précision de chaque modèle sur les données de test.
    """)
    
    st.markdown("---")
    
    st.subheader("😷 Détection de Masques Faciaux")
    
    mask_results_path = "mask_detection_results.png"
    if os.path.exists(mask_results_path):
        st.image(mask_results_path, 
                caption="Matrices de confusion - Détection de Masques (SVM, Random Forest, KNN, Ensemble)",
                use_container_width=True)
        
        st.info("""
        **Interprétation:**
        - Diagonale (bleu foncé) = Prédictions correctes
        - Hors diagonale = Erreurs de classification
        - Plus la diagonale est foncée, meilleur est le modèle
        
        **4 modèles testés:** SVM, Random Forest, KNN, Ensemble (vote majoritaire)
        """)
    else:
        st.warning(f"""
        ⚠️ Fichier `{mask_results_path}` introuvable.
        
        Pour générer cette visualisation, lancez:
        ```bash
        python backend/face_mask_detector.py
        ```
        """)
    
    st.markdown("---")
    
    st.subheader("😊 Détection d'Émotions Faciales")
    
    emotion_results_path = "emotion_detection_results.png"
    if os.path.exists(emotion_results_path):
        st.image(emotion_results_path,
                caption="Matrices de confusion - Détection d'Émotions (SVM, Random Forest)",
                use_container_width=True)
        
        st.info("""
        **Interprétation:**
        - 7 émotions détectées: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral
        - La matrice montre comment chaque émotion est classifiée
        - Les confusions fréquentes: Fear ↔ Sad, Surprise ↔ Fear
        
        **2 modèles testés:** SVM, Random Forest
        """)
        
        with st.expander("📊 Statistiques détaillées"):
            st.markdown("""
            **Émotions les plus faciles à détecter:**
            - Happy (😊) - Expression distinctive
            - Angry (😠) - Traits marqués
            
            **Émotions les plus difficiles:**
            - Disgust (🤢) - Similaire à Angry
            - Fear (😨) - Peut ressembler à Surprise
            - Sad (😢) - Peut être confondu avec Neutral
            """)
    else:
        st.warning(f"""
        ⚠️ Fichier `{emotion_results_path}` introuvable.
        
        Pour générer cette visualisation, lancez:
        ```bash
        python backend/emotion_detector.py
        ```
        """)
    
    st.markdown("---")
    
    st.subheader("📊 Comparaison des Systèmes")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric(
            label="🎯 Précision Masques",
            value="~92%",
            delta="Excellent",
            delta_color="normal"
        )
        st.markdown("""
        **Avantages:**
        - Tâche binaire (masque/pas masque)
        - Features distinctives (couleur, texture)
        - Dataset équilibré
        """)
    
    with col2:
        st.metric(
            label="🎯 Précision Émotions",
            value="~65%",
            delta="Modéré",
            delta_color="normal"
        )
        st.markdown("""
        **Défis:**
        - 7 classes à distinguer
        - Expressions faciales subtiles
        - Variations individuelles importantes
        """)


st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #6B7280; padding: 20px;'>
    <p><strong>😷 Système de Détection Masques & Émotions</strong></p>
    <p>Version 2.0 | Analyse Combinée Masque + Émotion</p>
    <p style='font-size: 0.8rem;'>Projet éducatif de Computer Vision</p>
</div>
""", unsafe_allow_html=True)