import cv2
import numpy as np
import pickle

model = pickle.load(open("model.pkl", "rb"))
pca = pickle.load(open("pca.pkl", "rb"))
labels = pickle.load(open("labels.pkl", "rb"))

img_path = input("Enter image path: ")

img = cv2.imread(img_path, 0)
img = cv2.resize(img, (100, 100))

data = img.flatten().reshape(1, -1)
data_pca = pca.transform(data)

pred = model.predict(data_pca)[0]

print("Predicted Person:", labels[pred])
