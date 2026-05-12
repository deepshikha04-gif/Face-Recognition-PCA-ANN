import cv2
import os
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
import pickle

data_path = "dataset"

X = []
y = []

label_map = {}

label_id = 0

for person in os.listdir(data_path):
    person_path = os.path.join(data_path, person)
    if not os.path.isdir(person_path):
        continue

    label_map[label_id] = person

    for img in os.listdir(person_path):
        img_path = os.path.join(person_path, img)
        img = cv2.imread(img_path, 0)
        img = cv2.resize(img, (100, 100))
        X.append(img.flatten())
        y.append(label_id)

    label_id += 1

X = np.array(X)
y = np.array(y)

pca = PCA(n_components=50)
X_pca = pca.fit_transform(X)

model = MLPClassifier(hidden_layer_sizes=(100,), max_iter=500)
model.fit(X_pca, y)

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(pca, open("pca.pkl", "wb"))
pickle.dump(label_map, open("labels.pkl", "wb"))

print("Training completed!")
