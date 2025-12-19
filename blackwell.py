import os
from ultralytics import YOLO

# --- CONFIG FOR RTX PRO 6000 (Blackwell) ---
# Start with 48. If stable, try 64.
TARGET_BATCH = 48 # ended up coming down to 20

CHECKPOINT_PATH = "runs/detect/train/weights/last.pt"

def train_model():
    if os.path.exists(CHECKPOINT_PATH):
        print(f"✅ Found checkpoint. Resuming on Blackwell...")
        model = YOLO(CHECKPOINT_PATH)
        model.train(resume=True)
    else:
        print(f"🚀 Starting fresh on RTX PRO 6000 with Batch: {TARGET_BATCH}")
        model = YOLO("../yolov8x.pt")
        
        model.train(
            data="hf_dataset.yaml",
            epochs=200,
            imgsz=1920,
            batch=TARGET_BATCH,
            device=0,         # Single GPU 
            rect=True,        # We can re-enable this! -- silently fails
            workers=16,       # Keep high to feed the fast GPU
            amp=True,         
            
            # Hyperparameters
            save_period=1, # this is what broke the system.
            cls=0.356,
            scale=0.281,
            mosaic=0.755,
            hsv_v=0.268
        )

if __name__ == "__main__":
    train_model()
