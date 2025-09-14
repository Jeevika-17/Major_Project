#!/usr/bin/env python
# coding: utf-8

# In[1]:


import yaml
import cv2



# In[2]:


from ultralytics import YOLO


# In[ ]:


with open(r'C:\Users\jeevi\OneDrive\Desktop\major_project\archive (1)\resized_dataset\data.yaml', 'r') as f:
    class_list = yaml.safe_load(f)['names']

# Load custom trained YOLOv8 model
model = YOLO(r'C:\Users\jeevi\Downloads\best.pt')
print("Model classes:", model.names)



# Open webcam
webcamera = cv2.VideoCapture(0)
# Optional: Set resolution
# webcamera.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
# webcamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

while True:
    success, frame = webcamera.read()
    if not success:
        break

    # Run object tracking/detection (adjust 'classes' index if needed)
    results = model.track(frame, conf=0.5, imgsz=640)

    # Draw total detections
    total = len(results[0].boxes) if results[0].boxes else 0
    cv2.putText(frame, f"Total: {total}", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Show result
    cv2.imshow("Live Camera", results[0].plot())

    if cv2.waitKey(1) == ord('q'):
        break

webcamera.release()
cv2.destroyAllWindows()


# In[ ]:




