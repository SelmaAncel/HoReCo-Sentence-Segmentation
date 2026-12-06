import os
import cv2
import numpy as np
from pose_format import Pose

POSE_DIR = r"D:\horeco\LSE_pose"
VIDEO_DIR = r"D:\horeco\LSE_mp4"
CACHE_DIR = r"D:\horeco\LSE_pose_cache"

BODY_POINTS = ["NOSE", "LEFT_EYE", "RIGHT_EYE", "LEFT_EAR", "RIGHT_EAR",
               "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
               "LEFT_WRIST", "RIGHT_WRIST"]
COMPONENTS = ["POSE_LANDMARKS", "LEFT_HAND_LANDMARKS", "RIGHT_HAND_LANDMARKS"]

FPS = 25

# NAME for NGT videos:
#NAME = "NGT-HoReCo_{}"

# NAME for VGT videos:
#NAME = "VGT_HoReCo_{:03d}"

# NAME for LSE videos:
NAME = "LSE_HoReCo_{:03d}"

# Pose header only stores a rounded fps (e.g. 49 instead of 49.89), so take the real FPS from the video
def source_fps(name):
    path = os.path.join(VIDEO_DIR, name + ".mp4")
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return float(fps)

def load_pose_features(name):
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, name + ".npz")
    if os.path.exists(cache):
        return np.load(cache)["X"]
    with open(os.path.join(POSE_DIR, name + ".pose"), "rb") as f:
        pose = Pose.read(f.read())

    # Centre on the shoulder midpoint and scale by the shoulder width
    pose.normalize(pose.header.normalization_info(p1=("POSE_LANDMARKS", "RIGHT_SHOULDER"), p2=("POSE_LANDMARKS", "LEFT_SHOULDER")))

    # Get body points and hands
    pose = pose.get_components(COMPONENTS, {"POSE_LANDMARKS": BODY_POINTS})

    # Only keep x and y
    data = np.ma.filled(pose.body.data[:, 0, :, :2], 0.0).astype(np.float32)

    # Resample to 25 FPS by taking the nearest frame
    old_fps = source_fps(name)
    n_new_frames = int((len(data) / old_fps) * FPS)
    old_frames = np.round((np.arange(n_new_frames) / FPS) * old_fps).astype(int)

    # Reshape to (frames, features)
    X = data[old_frames].reshape(n_new_frames, -1)
    np.savez(cache, X=X)
    return X

# Build the npz files
if __name__ == "__main__":
    for num in range(1, 298):
        name = NAME.format(num)
        if not os.path.exists(os.path.join(POSE_DIR, name + ".pose")):
            continue
        try:
            X = load_pose_features(name)
            print("Done", num, X.shape)
        except Exception as e:
            print("Error with file {}: {}".format(num, e))