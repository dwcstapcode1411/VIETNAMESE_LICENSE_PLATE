import cv2
import numpy as np
import os

def train_svm():
    print("Loading dataset...")
    if not os.path.exists("classifications.txt") or not os.path.exists("flattened_images.txt"):
        print("Error: Missing classifications.txt or flattened_images.txt")
        return

    npaClassifications = np.loadtxt("classifications.txt", np.float32)
    npaFlattenedImages = np.loadtxt("flattened_images.txt", np.float32)
    labels = npaClassifications.reshape((npaClassifications.size, 1))

    print(f"Loaded {npaFlattenedImages.shape[0]} samples.")

    # Cấu hình HOG Descriptor cho ảnh kích thước 20x30
    winSize = (20, 30)
    blockSize = (10, 10)
    blockStride = (5, 5)
    cellSize = (5, 5)
    nbins = 9
    hog = cv2.HOGDescriptor(winSize, blockSize, blockStride, cellSize, nbins, 1, -1, 0, 0.2, 1, 64)

    print("Extracting HOG features...")
    hog_features = []
    for row in npaFlattenedImages:
        img = row.reshape((30, 20)).astype(np.uint8)
        feature = hog.compute(img)
        hog_features.append(feature.flatten())

    hog_features = np.array(hog_features, np.float32)

    print("Training SVM model...")
    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_LINEAR)
    svm.train(hog_features, cv2.ml.ROW_SAMPLE, np.int32(labels))
    
    svm.save("svm_model.xml")
    print("Training complete! Model saved to 'svm_model.xml'.")

if __name__ == "__main__":
    train_svm()
