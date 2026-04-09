import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands

# MediaPipe Hand Connections definition
HAND_CONNECTIONS = mp_hands.HAND_CONNECTIONS

# Colors in BGR format for OpenCV
NEON_CYAN = (255, 252, 102)   # The outer glow color (cyan)
WHITE = (255, 255, 255)       # The inner core color
NEON_MAGENTA = (252, 102, 255) # BGR for Pink/Magenta inter-hand connections

def apply_neon_effect(frame, landmarks_list):
    """
    Takes a video frame and a list of hand landmarks and draws custom
    neon glowing lines acting as connections between joints.
    """
    h, w, c = frame.shape
    
    # Create empty black images to draw our lines on
    glow_overlay = np.zeros_like(frame)
    core_overlay = np.zeros_like(frame)

    for landmarks in landmarks_list:
        # Draw connections (bones)
        for connection in HAND_CONNECTIONS:
            start_idx = connection[0]
            end_idx = connection[1]
            try:
                start_pt = landmarks.landmark[start_idx]
                end_pt = landmarks.landmark[end_idx]
                
                # Convert normalized coordinates to pixel coordinates
                x1, y1 = int(start_pt.x * w), int(start_pt.y * h)
                x2, y2 = int(end_pt.x * w), int(end_pt.y * h)
                
                # Draw thick glow line (cyan)
                cv2.line(glow_overlay, (x1, y1), (x2, y2), NEON_CYAN, 8)
                # Draw thin core line (white)
                cv2.line(core_overlay, (x1, y1), (x2, y2), WHITE, 2)
            except Exception:
                pass

        # Draw joints (nodes)
        for lm in landmarks.landmark:
            cx, cy = int(lm.x * w), int(lm.y * h)
            # Thicker glow joint
            cv2.circle(glow_overlay, (cx, cy), 10, NEON_CYAN, -1)
            # Bright core joint
            cv2.circle(core_overlay, (cx, cy), 3, WHITE, -1)

    # Inter-hand connections
    if len(landmarks_list) == 2:
        hand1 = landmarks_list[0].landmark
        hand2 = landmarks_list[1].landmark
        
        # Connect the fingertips (Thumb=4, Index=8, Middle=12, Ring=16, Pinky=20)
        for tip_idx in [4, 8, 12, 16, 20]:
            try:
                hx1, hy1 = int(hand1[tip_idx].x * w), int(hand1[tip_idx].y * h)
                hx2, hy2 = int(hand2[tip_idx].x * w), int(hand2[tip_idx].y * h)
                
                # Draw thick glow line (magenta)
                cv2.line(glow_overlay, (hx1, hy1), (hx2, hy2), NEON_MAGENTA, 6)
                # Draw thin core line (white)
                cv2.line(core_overlay, (hx1, hy1), (hx2, hy2), WHITE, 2)
            except Exception:
                pass

    # Blur the glow layer heavily to create the "neon aura" effect
    # The kernel size (21, 21) dictates how spread out the blur is
    glow_overlay = cv2.GaussianBlur(glow_overlay, (21, 21), 0)
    
    # Add the glow layer and the core layer onto the original frame
    # cv2.add safely caps values at 255 without overflowing
    frame = cv2.add(frame, glow_overlay)
    frame = cv2.add(frame, core_overlay)
    
    return frame

def main():
    print("Initializing Neural Trace... (Press 'q' to quit the window)")
    cap = cv2.VideoCapture(0)
    
    # We set tracking and detection confidences for smoother lines
    with mp_hands.Hands(
        model_complexity=0,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
        max_num_hands=2) as hands:
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Failed to read from camera. Retrying...")
                continue

            # Flip the frame horizontally for a mirror effect (selfie-view)
            frame = cv2.flip(frame, 1)

            # MediaPipe requires RGB images, but OpenCV reads as BGR
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # To improve performance, mark the image as not writeable to pass by reference
            image_rgb.flags.writeable = False
            results = hands.process(image_rgb)
            
            # Apply our neon drawing
            if results.multi_hand_landmarks:
                frame = apply_neon_effect(frame, results.multi_hand_landmarks)
                
            # Render on-screen HUD
            cv2.putText(frame, "Neural Trace (Python)", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, WHITE, 2)
            cv2.putText(frame, "Press 'q' to exit", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)

            # Display the final composite frame
            cv2.imshow('Hand Tracker Matrix', frame)
            
            # Break loop when 'q' key is pressed
            if cv2.waitKey(5) & 0xFF == ord('q'):
                break
                
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
