import os

try:
    import fasttext
    HAS_FASTTEXT = True
except ImportError:
    HAS_FASTTEXT = False
    print("⚠️ fasttext is not installed. Language identification will fallback to ASR detected language.")

class LanguageIdentifier:
    """
    Identifies language from text using fasttext.
    Falls back to ASR detected language if the model is not loaded.
    """
    def __init__(self, model_path: str = "models/lid.176.bin"):
        self.model_path = model_path
        self.model = None
        
        if HAS_FASTTEXT:
            if os.path.exists(self.model_path):
                try:
                    self.model = fasttext.load_model(self.model_path)
                    print("✅ fastText LID model loaded successfully.")
                except Exception as e:
                    print(f"⚠️ Failed to load fastText model at {self.model_path}: {e}")
            else:
                print(f"fastText model file not found at {self.model_path}. Will download if needed or fallback.")

    def identify_language(self, text: str, fallback_lang: str = "en") -> str:
        """
        Predicts language from text. Returns ISO 639-1 language code (e.g. 'en', 'es', 'hi').
        """
        if not text.strip():
            return fallback_lang
            
        if self.model is not None:
            try:
                predictions = self.model.predict(text, k=1)
                # Label format: __label__en
                label = predictions[0][0].replace("__label__", "")
                # Map ISO three-letter or multi-character codes if needed
                # GlotLID/fasttext uses standard labels
                if label in ["en", "eng"]:
                    return "en"
                elif label in ["es", "spa", "esp"]:
                    return "es"
                elif label in ["hi", "hin"]:
                    return "hi"
                return label[:2] # Default to 2-letter prefix
            except Exception as e:
                print(f"Error in fasttext prediction: {e}")
                
        # Fallback to ASR-level language code
        return fallback_lang
