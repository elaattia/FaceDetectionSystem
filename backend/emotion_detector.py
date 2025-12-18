import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from skimage.feature import hog, local_binary_pattern
import os
import pickle
import warnings
warnings.filterwarnings('ignore')



class EmotionPreprocessing:
    """Prétraitement pour émotions"""
    
    @staticmethod
    def load_and_preprocess(image_path, target_size=(48, 48)):
        """Charge et prétraite image d'émotion"""
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Erreur: {image_path}")
        
        img = cv2.resize(img, target_size)
        
        img = cv2.equalizeHist(img)
        
        return img



class EmotionFeatureExtractor:
    """Features pour émotions"""
    
    @staticmethod
    def extract_hog(image):
        """HOG pour émotions"""
        features = hog(
            image,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            feature_vector=True
        )
        return features
    
    @staticmethod
    def extract_lbp(image):
        """LBP pour texture faciale"""
        lbp = local_binary_pattern(image, P=8, R=1, method='uniform')
        hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10))
        hist = hist.astype("float") / (hist.sum() + 1e-7)
        return hist
    
    @staticmethod
    def extract_pixel_features(image):
        """Statistiques des pixels"""
        features = [
            np.mean(image),
            np.std(image),
            np.min(image),
            np.max(image),
            np.median(image)
        ]
        return np.array(features)
    
    @staticmethod
    def extract_all(image):
        """Combine toutes les features"""
        hog_feat = EmotionFeatureExtractor.extract_hog(image)
        lbp_feat = EmotionFeatureExtractor.extract_lbp(image)
        pixel_feat = EmotionFeatureExtractor.extract_pixel_features(image)
        
        return np.concatenate([hog_feat, lbp_feat, pixel_feat])



class EmotionDataLoader:
    """Charge les données d'émotions"""
    
    @staticmethod
    def load_dataset(train_path, test_path, max_per_class=300):
        """Charge le dataset FER2013"""
        print("🔄 Chargement des émotions...")
        
        emotions = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
        
        train_data, train_labels = [], []
        test_data, test_labels = [], []
        
        
        for emotion in emotions:
            class_path = os.path.join(train_path, emotion)
            if not os.path.exists(class_path):
                continue
            
            images = os.listdir(class_path)[:max_per_class]
            
            for idx, img_name in enumerate(images):
                try:
                    img_path = os.path.join(class_path, img_name)
                    img = EmotionPreprocessing.load_and_preprocess(img_path)
                    features = EmotionFeatureExtractor.extract_all(img)
                    
                    train_data.append(features)
                    train_labels.append(emotion)
                    
                    if (idx + 1) % 50 == 0:
                        print(f"   {emotion}: {idx + 1}/{len(images)}")
                
                except:
                    pass
        
        for emotion in emotions:
            class_path = os.path.join(test_path, emotion)
            if not os.path.exists(class_path):
                continue
            
            images = os.listdir(class_path)[:100]
            
            for img_name in images:
                try:
                    img_path = os.path.join(class_path, img_name)
                    img = EmotionPreprocessing.load_and_preprocess(img_path)
                    features = EmotionFeatureExtractor.extract_all(img)
                    
                    test_data.append(features)
                    test_labels.append(emotion)
                except:
                    pass
        
        print(f"✅ Train: {len(train_data)} | Test: {len(test_data)}")
        
        return np.array(train_data), np.array(train_labels), np.array(test_data), np.array(test_labels)



class EmotionDetectionSystem:
    """Système de détection d'émotions"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=100)
        
        self.svm_model = SVC(kernel='rbf', probability=True, C=1.0, gamma='scale')
        self.rf_model = RandomForestClassifier(n_estimators=150, max_depth=15, random_state=42)
        
        self.models = {
            'SVM': self.svm_model,
            'Random Forest': self.rf_model
        }
        
        self.emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
        self.emotion_emoji = {
            'angry': '😠',
            'disgust': '🤢',
            'fear': '😨',
            'happy': '😊',
            'sad': '😢',
            'surprise': '😲',
            'neutral': '😐'
        }
        
        self.results = {}
    
    def train(self, X_train, y_train):
        """Entraîne"""
        print("\nEntraînement émotions...")
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_train_final = self.pca.fit_transform(X_train_scaled)
        
        print(f"Features: {X_train.shape[1]} → {X_train_final.shape[1]}")
        
        for name, model in self.models.items():
            print(f"   {name}...")
            model.fit(X_train_final, y_train)
            print(f"   {name}")
        
        print(" Terminé!\n")
    
    def evaluate(self, X_test, y_test):
        """Évalue et STOCKE les résultats"""
        print(" Évaluation émotions...")
        
        X_test_scaled = self.scaler.transform(X_test)
        X_test_final = self.pca.transform(X_test_scaled)
        
        for name, model in self.models.items():
            y_pred = model.predict(X_test_final)
            accuracy = accuracy_score(y_test, y_pred)
            cm = confusion_matrix(y_test, y_pred, labels=self.emotion_labels)
            
            self.results[name] = {
                'accuracy': accuracy,
                'confusion_matrix': cm,
                'y_test': y_test,
                'y_pred': y_pred
            }
            
            print(f"\n{'='*60}")
            print(f"📈 {name}: {accuracy*100:.2f}%")
            print(f"{'='*60}")
            print(classification_report(y_test, y_pred, target_names=self.emotion_labels))
        
        return self.results
    
    def plot_results(self):
        """NOUVELLE MÉTHODE: Visualise les matrices de confusion"""
        if not self.results:
            print("⚠️ Pas de résultats à afficher. Lancez evaluate() d'abord.")
            return
        
        num_models = len(self.results)
        fig, axes = plt.subplots(1, num_models, figsize=(8 * num_models, 6))
        
        if num_models == 1:
            axes = [axes]
        
        for idx, (name, result) in enumerate(self.results.items()):
            sns.heatmap(
                result['confusion_matrix'],
                annot=True,
                fmt='d',
                cmap='YlOrRd',
                xticklabels=self.emotion_labels,
                yticklabels=self.emotion_labels,
                ax=axes[idx],
                cbar_kws={'label': 'Nombre de prédictions'}
            )
            axes[idx].set_title(f"{name}\nAccuracy: {result['accuracy']*100:.2f}%", 
                               fontsize=14, fontweight='bold')
            axes[idx].set_xlabel('Prédiction', fontsize=12)
            axes[idx].set_ylabel('Vérité', fontsize=12)
            
            axes[idx].set_xticklabels(axes[idx].get_xticklabels(), rotation=45, ha='right')
            axes[idx].set_yticklabels(axes[idx].get_yticklabels(), rotation=0)
        
        plt.tight_layout()
        plt.savefig('emotion_detection_results.png', dpi=300, bbox_inches='tight')
        print("✅ Résultats sauvegardés: emotion_detection_results.png")
        plt.close()
    
    def save_models(self, filename='models/emotion_model.pkl'):
        """Sauvegarde"""
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        
        data = {
            'models': self.models,
            'scaler': self.scaler,
            'pca': self.pca
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(data, f)
        
        print(f"✅ Sauvegardé: {filename}")
    
    def load_models(self, filename='models/emotion_model.pkl'):
        """Charge"""
        with open(filename, 'rb') as f:
            data = pickle.load(f)
        
        self.models = data['models']
        self.scaler = data['scaler']
        self.pca = data['pca']
        
        print(f"✅ Chargé: {filename}")
    
    def predict_emotion(self, image_path):
        """Prédit émotion"""
        img = EmotionPreprocessing.load_and_preprocess(image_path)
        features = EmotionFeatureExtractor.extract_all(img)
        features = features.reshape(1, -1)
        
        features_scaled = self.scaler.transform(features)
        features_final = self.pca.transform(features_scaled)
        
        predictions = {}
        for name, model in self.models.items():
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(features_final)[0]
                pred_idx = np.argmax(proba)
                emotion = self.emotion_labels[pred_idx]
                confidence = proba[pred_idx] * 100
            else:
                emotion = model.predict(features_final)[0]
                confidence = None
            
            predictions[name] = {
                'emotion': emotion,
                'emoji': self.emotion_emoji.get(emotion, '😐'),
                'confidence': confidence
            }
        
        return predictions



def main():
    """Fonction principale"""
    print("="*70)
    print("  😊 SYSTÈME DE DÉTECTION D'ÉMOTIONS")
    print("="*70)
    
    TRAIN_PATH = 'data_emotions/train'
    TEST_PATH = 'data_emotions/test'
    
    if not os.path.exists(TRAIN_PATH):
        print("❌ Dossier data_emotions/train introuvable!")
        print("📥 Téléchargez depuis:")
        print("   https://www.kaggle.com/datasets/msambare/fer2013")
        return
    
    X_train, y_train, X_test, y_test = EmotionDataLoader.load_dataset(
        TRAIN_PATH, TEST_PATH, max_per_class=300
    )
    
    system = EmotionDetectionSystem()
    system.train(X_train, y_train)
    system.evaluate(X_test, y_test)
    
    system.plot_results()
    
    system.save_models()
    
    print("\n" + "="*70)
    print("✅ TERMINÉ!")
    print("="*70)

if __name__ == "__main__":
    main()