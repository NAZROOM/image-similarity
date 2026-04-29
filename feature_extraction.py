import cv2

def extract_features(image_path):
    img = cv2.imread(image_path)

    if img is None:
        raise ValueError(f"Image not found: {image_path}")

    img = cv2.resize(img, (100, 100))
    return img.flatten()