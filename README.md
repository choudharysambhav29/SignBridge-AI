# SignBridge AI
**Breaking Communication Barriers Through Real-Time ASL Alphabet Recognition**

SignBridge AI is a full-stack computer vision and machine learning web application that detects American Sign Language (ASL) fingerspelling gestures (A–Z) via webcam and translates them into readable text and spoken audio in real time.

## Architecture Overview
- **Frontend:** HTML5, CSS3, Vanilla JavaScript (WebRTC Camera & Web Speech API)
- **Computer Vision:** MediaPipe Hands (21 3D landmarks) & OpenCV
- **Machine Learning:** Scikit-learn (Random Forest Classifier trained on normalized hand landmarks)
- **Backend:** FastAPI & SQLite

## Project Status
- [x] Phase 1: Project Foundation & Repository Setup
- [ ] Phase 2: Webcam & Hand Landmark Tracking
- [ ] Phase 3: Dataset Preparation & Normalization
- [ ] Phase 4: Gesture Classification Model Training
- [ ] Phase 5: FastAPI & Frontend Integration
- [ ] Phase 6: Text Builder, TTS, Dictionary & Practice Mode
- [ ] Phase 7: Motion Recognition (J & Z) & Analytics
- [ ] Phase 8: Testing & Cloud Deployment