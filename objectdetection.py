import json

import cv2
import numpy as np

min_score = 0.5
size = 640
strides = [8,16,32]
font = cv2.FONT_HERSHEY_COMPLEX

with open("labels.json") as file:
    coco = json.load(file)['coco']
Names = [coco[key] for key in sorted(coco, key=int)]

net = cv2.dnn.readNetFromONNX("detector.onnx")

cells = [size// stride for stride in strides]
grid = np.concatenate([np.indices((n,n))[::-1].reshape(2, -1).T for n in cells])
stride = np.concatenate([np.full((n * n, 1), s) for n, s in zip(cells, strides)])

def detect(frame):
    height, widht = frame.shape[:2]
    scale = min(size/height, size/widht)
    small = cv2.resize(frame, (round(widht*scale), round(height*scale)))
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[:small.shape[0], :small.shape[1]] = small

    net.setInput(cv2.dnn.blobFromImage(canvas))
    output = net.forward()[0]

    centres = (output[:,:2] + grid) * stride
    sizes= np.exp(output[:, 2:4]) * stride
    scores = output[:,4:5] * output[:, 5:]
    class_ids = scores.argmax(axis=1)
    confidences = scores.max(axis = 1)

    boxes = (np.hstack([centres - sizes / 2, sizes]) / scale).astype(int)
    keep = cv2.dnn.NMSBoxesBatched(boxes.tolist(), confidences.tolist(), class_ids.tolist(), min_score, 0.5)
    return [(Names[class_ids[i]], boxes[i]) for i in keep]

video = cv2.VideoCapture(0)

while True:
    ok, frame = video.read()
    if not ok:
        break
    for name, (x,y,w,h) in detect(frame):
        hsv = np.uint8([[[Names.index(name) * 29 % 180, 255, 255]]])
        color = tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0])
        cv2.rectangle(frame, (x,y), (x+w, y+h), color, 2)
        cv2.putText(frame, name, (x, y-6), font, 0.6, color, 2)
    cv2.imshow("live detect", frame)
    if cv2.waitKey(1) & 255 ==ord('q'):
        break

video.release()
cv2.destroyAllWindows()