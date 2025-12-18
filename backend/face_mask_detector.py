import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from skimage.feature import hog, local_binary_pattern
import os
import pickle
import warnings
import gc
warnings.filterwarnings('ignore')




class FacePreprocessing:
    """Prétraitement pour détection de visages"""
    
    @staticmethod
    def load_and_preprocess(image_path, target_size=(128, 128)):
        """Charge et prétraite une image de visage"""
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Impossible de charger: {image_path}")
        

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, target_size)
        
        
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        
        return gray
    
    @staticmethod
    def enhance_face(image):
        """Améliore la qualité de l'image du visage"""
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(image)
        
        denoised = cv2.fastNlMeansDenoising(enhanced, None, 10, 7, 21)
        
        return denoised



class FaceMaskFeatureExtractor:
    """Extraction de features spécifiques aux masques"""
    
    @staticmethod
    def extract_hog_features(image):
        """HOG optimisé pour visages"""
        features = hog(
            image,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            feature_vector=True
        )
        return features
    
    @staticmethod
    def extract_lbp_features(image):
        """LBP pour texture du visage"""
        lbp = local_binary_pattern(image, P=24, R=3, method='uniform')
        hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 27), range=(0, 26))
        hist = hist.astype("float")
        hist /= (hist.sum() + 1e-7)
        return hist
    
    @staticmethod
    def extract_color_features(image_rgb):
        """Features de couleur (pour masques colorés)"""
        features = []
        
        for channel in cv2.split(image_rgb):
            features.extend([
                np.mean(channel),
                np.std(channel),
                np.median(channel)
            ])
        
        return np.array(features)
    
    @staticmethod
    def extract_edge_features(image):
        """Caractéristiques des contours"""
        sobelx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        
        features = [
            np.mean(np.abs(sobelx)),
            np.std(sobelx),
            np.mean(np.abs(sobely)),
            np.std(sobely)
        ]
        
        return np.array(features)
    
    @staticmethod
    def extract_all_features(image_gray, image_rgb=None):
        """Combine toutes les features"""
        hog_feat = FaceMaskFeatureExtractor.extract_hog_features(image_gray)
        lbp_feat = FaceMaskFeatureExtractor.extract_lbp_features(image_gray)
        edge_feat = FaceMaskFeatureExtractor.extract_edge_features(image_gray)
        
        if image_rgb is not None:
            color_feat = FaceMaskFeatureExtractor.extract_color_features(image_rgb)
            return np.concatenate([hog_feat, lbp_feat, edge_feat, color_feat])
        
        return np.concatenate([hog_feat, lbp_feat, edge_feat])



class MaskDataLoader:
    """Charge les données de masques"""
    
    @staticmethod
    def load_dataset(train_path, test_path, max_samples_per_class=500):
        """Charge le dataset de masques faciaux"""
        print("🔄 Chargement des données de masques...")
        
        train_data, train_labels = [], []
        test_data, test_labels = [], []
        
        classes = ['with_mask', 'without_mask']
        
        for class_name in classes:
            class_path = os.path.join(train_path, class_name)
            images = os.listdir(class_path)
            
            import random
            random.shuffle(images)
            images = images[:max_samples_per_class]
            
            for idx, img_name in enumerate(images):
                img_path = os.path.join(class_path, img_name)
                try:
                    img_gray = FacePreprocessing.load_and_preprocess(img_path)
                    img_gray = FacePreprocessing.enhance_face(img_gray)
                    
                    features = FaceMaskFeatureExtractor.extract_all_features(img_gray)
                    train_data.append(features)
                    train_labels.append(class_name)
                    
                    if (idx + 1) % 100 == 0:
                        print(f"   {class_name}: {idx + 1}/{len(images)}")
                
                except Exception as e:
                    print(f"⚠️ Erreur: {e}")
        
        gc.collect()
        
        for class_name in classes:
            class_path = os.path.join(test_path, class_name)
            images = os.listdir(class_path)[:200]  # Limiter test
            
            for img_name in images:
                img_path = os.path.join(class_path, img_name)
                try:
                    img_gray = FacePreprocessing.load_and_preprocess(img_path)
                    img_gray = FacePreprocessing.enhance_face(img_gray)
                    
                    features = FaceMaskFeatureExtractor.extract_all_features(img_gray)
                    test_data.append(features)
                    test_labels.append(class_name)
                
                except:
                    pass
        
        print(f"✅ Train: {len(train_data)} | Test: {len(test_data)}")
        
        return np.array(train_data), np.array(train_labels), np.array(test_data), np.array(test_labels)



class FaceMaskDetectionSystem:
    """Système de détection de masques faciaux"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=150)
        
        
        self.svm_model = SVC(kernel='rbf', probability=True, C=10, gamma='scale', class_weight='balanced')
        self.rf_model = RandomForestClassifier(n_estimators=200, max_depth=20, class_weight='balanced', random_state=42)
        self.knn_model = KNeighborsClassifier(n_neighbors=7)
        
        self.ensemble = VotingClassifier(
            estimators=[
                ('svm', self.svm_model),
                ('rf', self.rf_model),
                ('knn', self.knn_model)
            ],
            voting='soft'
        )
        
        self.models = {
            'SVM': self.svm_model,
            'Random Forest': self.rf_model,
            'KNN': self.knn_model,
            'Ensemble': self.ensemble
        }
        
        self.results = {}
    
    def train(self, X_train, y_train):
        """Entraîne les modèles"""
        print("\n Entraînement des modèles...")
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_train_final = self.pca.fit_transform(X_train_scaled)
        
        print(f"📊 Features: {X_train.shape[1]} → {X_train_final.shape[1]}")
        
        for name, model in self.models.items():
            print(f"  ⏳ {name}...")
            model.fit(X_train_final, y_train)
            print(f"  ✅ {name} entraîné")
        
        print("✅ Entraînement terminé!\n")
    
    def evaluate(self, X_test, y_test):
        """Évalue les modèles"""
        print("📊 Évaluation...")
        
        X_test_scaled = self.scaler.transform(X_test)
        X_test_final = self.pca.transform(X_test_scaled)
        
        for name, model in self.models.items():
            y_pred = model.predict(X_test_final)
            accuracy = accuracy_score(y_test, y_pred)
            cm = confusion_matrix(y_test, y_pred)
            
            self.results[name] = {
                'accuracy': accuracy,
                'confusion_matrix': cm
            }
            
            print(f"\n{'='*60}")
            print(f"📈 {name}: {accuracy*100:.2f}%")
            print(f"{'='*60}")
            print(classification_report(y_test, y_pred))
        
        return self.results
    
    def plot_results(self):
        """Visualise les résultats"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.ravel()
        
        for idx, (name, result) in enumerate(self.results.items()):
            sns.heatmap(
                result['confusion_matrix'],
                annot=True,
                fmt='d',
                cmap='Blues',
                xticklabels=['With Mask', 'Without Mask'],
                yticklabels=['With Mask', 'Without Mask'],
                ax=axes[idx]
            )
            axes[idx].set_title(f"{name}\nAccuracy: {result['accuracy']*100:.2f}%")
        
        plt.tight_layout()
        plt.savefig('mask_detection_results.png', dpi=300)
        print("✅ Résultats sauvegardés: mask_detection_results.png")
        plt.close()
    
    def save_models(self, filename='models/face_mask_model.pkl'):
        """Sauvegarde les modèles"""
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        
        model_data = {
            'models': self.models,
            'scaler': self.scaler,
            'pca': self.pca
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"✅ Modèles sauvegardés: {filename}")
    
    def load_models(self, filename='models/face_mask_model.pkl'):
        """Charge les modèles"""
        with open(filename, 'rb') as f:
            model_data = pickle.load(f)
        
        self.models = model_data['models']
        self.scaler = model_data['scaler']
        self.pca = model_data['pca']
        
        print(f"✅ Modèles chargés: {filename}")
    
    def predict_image(self, image_path):
        """Prédit pour une image"""
        img_gray = FacePreprocessing.load_and_preprocess(image_path)
        img_gray = FacePreprocessing.enhance_face(img_gray)
        
        features = FaceMaskFeatureExtractor.extract_all_features(img_gray)
        features = features.reshape(1, -1)
        
        features_scaled = self.scaler.transform(features)
        features_final = self.pca.transform(features_scaled)
        
        predictions = {}
        for name, model in self.models.items():
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(features_final)[0]
                pred_idx = np.argmax(proba)
                pred = ['with_mask', 'without_mask'][pred_idx]
                confidence = proba[pred_idx] * 100
            else:
                pred = model.predict(features_final)[0]
                confidence = None
            
            predictions[name] = {
                'prediction': pred,
                'confidence': confidence
            }
        
        return predictions



def main():
    """Fonction principale"""
    print("="*70)
    print("  😷 SYSTÈME DE DÉTECTION DE MASQUES FACIAUX")
    print("="*70)
    
    TRAIN_PATH = 'data/train'
    TEST_PATH = 'data/test'
    
    if not os.path.exists(TRAIN_PATH):
        print("❌ Dossier data/train introuvable!")
        print("📥 Téléchargez le dataset depuis Kaggle:")
        print("   https://www.kaggle.com/datasets/omkargurav/face-mask-dataset")
        return
    
    X_train, y_train, X_test, y_test = MaskDataLoader.load_dataset(
        TRAIN_PATH, TEST_PATH, max_samples_per_class=500
    )
    
    system = FaceMaskDetectionSystem()
    system.train(X_train, y_train)
    
    system.evaluate(X_test, y_test)
    system.plot_results()
    
    system.plot_results()

    
    system.save_models()
    
    print("\n" + "="*70)
    print("✅ ENTRAÎNEMENT TERMINÉ!")
    print("="*70)

if __name__ == "__main__":
    main()