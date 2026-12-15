"""Load your own MSF-EfficientNet-B0 best checkpoint; run from the exported bundle."""
from pathlib import Path
import cv2
import torch
from msf_blur_steel import MSFEfficientNetSteel, fusion, CLASS_NAMES

def predict(image_path, checkpoint_path, device="cpu"):
    checkpoint=torch.load(checkpoint_path,map_location="cpu",weights_only=True)
    model=MSFEfficientNetSteel(**checkpoint["model_kwargs"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"],strict=True);model.eval()
    gray=cv2.imread(str(image_path),cv2.IMREAD_GRAYSCALE)
    if gray is None: raise ValueError("Cannot read image")
    gray=cv2.resize(gray,(224,224),interpolation=cv2.INTER_LINEAR)
    a=fusion(gray,checkpoint["input_mode"])
    x=torch.from_numpy(a).permute(2,0,1).float()/255
    x=(x-torch.tensor(checkpoint["norm_mean"]).view(3,1,1))/torch.tensor(checkpoint["norm_std"]).view(3,1,1)
    with torch.inference_mode(): probs=model(x.unsqueeze(0).to(device)).softmax(1)[0].cpu()
    return {name:float(probs[i]) for i,name in enumerate(CLASS_NAMES)}
