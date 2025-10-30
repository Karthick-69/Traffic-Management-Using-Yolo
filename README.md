# 🚦 Traffic & Ambulance Management System - Setup Guide

## Project Overview
Smart traffic management system with ambulance priority routing for Smart India Hackathon 2024.

## 📋 Prerequisites

### System Requirements
- Python 3.8 or higher
- 4GB RAM minimum (8GB recommended for smooth YOLO processing)
- Webcam or Android phone (for IP webcam)

### Required Software
1. **Python 3.8+** - [Download](https://python.org)
2. **Git** (optional) - For cloning repository
3. **IP Webcam App** (Android) - From Play Store

## 🚀 Step-by-Step Setup Instructions

### Step 1: Create Project Directory
```bash
# Create project folder
mkdir traffic-ambulance-system
cd traffic-ambulance-system
```

### Step 2: Set Up Virtual Environment
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# For Windows:
venv\Scripts\activate
# For Mac/Linux:
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
# Install required packages
pip install streamlit==1.28.0
pip install opencv-python==4.8.1.78
pip install ultralytics==8.0.200
pip install numpy==1.24.3
pip install requests==2.31.0
pip install folium==0.14.0
pip install streamlit-folium==0.13.0
pip install Pillow==10.0.0

# For YOLO (this will install PyTorch automatically)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### Step 4: Create Project Files

Create the following files in your project directory:

1. **app.py** - Main application file (provided above)
2. **sms_service.py** - SMS service module (provided above)
3. **requirements.txt** - Dependencies list (provided above)

### Step 5: Setup IP Webcam (Using Android Phone)

#### On Your Android Phone (Galaxy M34):
1. Install **IP Webcam** app from Play Store
2. Open the app and configure:
   - Video preferences → Resolution: 640x480 (for faster processing)
   - Video preferences → Quality: 50-70
   - Video preferences → FPS limit: 15-20
3. Scroll down and tap **"Start server"**
4. Note the IP address shown (e.g., `http://192.168.1.100:8080`)

#### On Your Computer:
1. Ensure both phone and computer are on the same WiFi network
2. Test connection: Open browser and go to `http://[YOUR_IP]:8080`
3. The video feed URL will be: `http://[YOUR_IP]:8080/video`

### Step 6: Prepare Sample Video (Optional)

For demo without live camera:
```bash
# Download a sample traffic video and save as 'sample.mp4' in project folder
# You can use any traffic video from YouTube or record your own
```

### Step 7: Configure SMS Service (Optional)

#### Option A: Fast2SMS (Recommended for India)
1. Sign up at [fast2sms.com](https://www.fast2sms.com)
2. Get your API key from dashboard
3. Add to `app.py`:
```python
SMS_API_KEY = "your-fast2sms-api-key"
```

#### Option B: Run in Demo Mode
- No configuration needed
- SMS notifications will be simulated

### Step 8: Run the Application

```bash
# Make sure you're in project directory with virtual environment activated
streamlit run app.py
```

The application will:
1. Open in your browser at `http://localhost:8501`
2. Download YOLOv8 model on first run (about 6MB)

## 🎮 How to Use the System

### 1. Initial Setup
- Select video source from sidebar:
  - **Demo Video**: Use pre-recorded video
  - **IP Webcam**: Enter your phone's IP address
  - **Local Webcam**: Use computer's webcam

### 2. Start Monitoring
- Click **"🚀 Start Processing"** button
- System will begin analyzing video feed

### 3. Monitor Dashboard
- **Live Feed Tab**: See real-time video with detections
- **Route Map Tab**: View ambulance routing when detected
- **Event Log Tab**: Check notification history
- **Driver Database Tab**: Manage ambulance drivers

### 4. Traffic Signal Logic
- **RED Signal**: Vehicle count ≤ 15
- **GREEN Signal**: Vehicle count > 15 OR ambulance detected

## 📁 Project Structure
```
traffic-ambulance-system/
│
├── app.py                 # Main Streamlit application
├── sms_service.py         # SMS notification service
├── requirements.txt       # Python dependencies
├── ambulance_drivers.db   # SQLite database (auto-created)
├── sample.mp4            # Sample video (optional)
└── yolov8n.pt            # YOLO model (auto-downloaded)
```

## 🔧 Troubleshooting

### Common Issues and Solutions

#### 1. YOLO Model Download Error
```bash
# Manually download model
pip install --upgrade ultralytics
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```

#### 2. OpenCV Import Error
```bash
# Reinstall OpenCV
pip uninstall opencv-python
pip install opencv-python-headless
```

#### 3. IP Webcam Connection Failed
- Check both devices are on same network
- Disable firewall temporarily
- Try accessing IP in browser first

#### 4. Streamlit Port Already in Use
```bash
# Run on different port
streamlit run app.py --server.port 8502
```

#### 5. Low FPS / Slow Processing
- Use smaller YOLO model (yolov8n.pt)
- Reduce video resolution
- Increase frame skip rate

## 🎯 Demo Presentation Tips

### For SIH Presentation:

1. **Pre-setup Checklist**:
   - [ ] Test all components individually
   - [ ] Have backup video file ready
   - [ ] Pre-populate driver database
   - [ ] Test on presentation laptop

2. **Live Demo Flow**:
   - Start with explaining the problem statement
   - Show system architecture diagram
   - Demonstrate vehicle counting
   - Trigger ambulance detection
   - Show automatic route generation
   - Display SMS notification (demo mode)

3. **Backup Options**:
   - Record screen video of working system
   - Have screenshots ready
   - Prepare sample outputs

## 📊 Performance Optimization

### For Better Performance:
```python
# In app.py, modify these parameters:

# Reduce processing load
frame = cv2.resize(frame, (320, 240))  # Smaller size

# Skip frames
frame