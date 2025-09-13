import time
import random
import os
import cv2
import numpy as np

# --- Hardware Integration ---
try:
    import cv2
    cap = None
    open_leaf_templates = []
    closed_leaf_templates = []
except ImportError:
    print("Warning: OpenCV (cv2) not found. Camera functions will be simulated.")
    cv2 = None

try:
    import RPi.GPIO as GPIO
    MOTOR_SERVO_PIN = None
    pwm = None
except ImportError:
    print("Warning: RPi.GPIO not found. GPIO functions (Servo) will be simulated.")
    GPIO = None

try:
    from RPLCD import CharLCD
    lcd = None
except ImportError:
    print("Warning: RPLCD library not found. LCD output will be simulated in console.")
    CharLCD = None

# --- Configuration Parameters ---
HABITUATION_THRESHOLD = 5
REOPEN_DELAY_MIN = 10
REOPEN_DELAY_MAX = 20
CHECK_INTERVAL = 2
HABITUATION_RESET_DELAY = 300
MIN_TOUCH_INTERVAL = 15

# --- Dynamic Habituation Detection Parameters ---
HABITUATION_DETECTION_COUNT = 3
POST_TOUCH_CHECK_DELAY = 1.5

# --- Servo Motor Specific Configuration ---
SERVO_START_ANGLE_DC = 2.5
SERVO_END_ANGLE_DC = 12.5
SERVO_SWEEP_DURATION = 2.0
SERVO_HOLD_TIME = 0.5
SERVO_MOVE_TIME = 1.0

# Parallel LCD Display Pin Configuration (BCM GPIO Numbers)
LCD_RS = 25
LCD_E = 24
LCD_D4 = 23
LCD_D5 = 17
LCD_D6 = 18
LCD_D7 = 22

LCD_COLS = 20
LCD_ROWS = 4

# --- Global State Variables ---
pre_habituation_touch_count = 0
post_habituation_touch_count = 0
last_touch_time = 0
is_habituated = False
is_plant_habituated_by_detection = False
habituation_start_time = 0
current_leaf_state = 'closed'
last_motor_trigger_time = 0
consecutive_no_closure_count = 0

# --- Helper function for LCD output ---
def display_status(line1="", line2="", line3="", line4=""):
    """Helper function to write text to the LCD (or console if LCD not available)."""
    if lcd:
        lcd.clear()
        lcd.cursor_pos = (0, 0)
        lcd.write_string(line1.ljust(LCD_COLS))
        lcd.cursor_pos = (1, 0)
        lcd.write_string(line2.ljust(LCD_COLS))
        lcd.cursor_pos = (2, 0)
        lcd.write_string(line3.ljust(LCD_COLS))
        lcd.cursor_pos = (3, 0)
        lcd.write_string(line4.ljust(LCD_COLS))
    else:
        print(f"--- STATUS DISPLAY ---")
        print(f"  {line1}")
        print(f"  {line2}")
        print(f"  {line3}")
        print(f"  {line4}")
        print(f"--------------------")

def lcd_scroll_text(text, row, delay=0.2):
    """Scrolls text on a specific LCD row."""
    if lcd:
        padded_text = " " * LCD_COLS + text + " " * LCD_COLS
        for i in range(len(padded_text) - LCD_COLS + 1):
            lcd.cursor_pos = (row, 0)
            lcd.write_string(padded_text[i:i+LCD_COLS])
            time.sleep(delay)
    else:
        print(f"Scrolling (Simulated): {text}")

def lcd_blink_text(text, row, col, duration=2, interval=0.5):
    """Blinks text on LCD for a duration."""
    if lcd:
        start_time = time.time()
        while (time.time() - start_time) < duration:
            lcd.cursor_pos = (row, col)
            lcd.write_string(text.ljust(LCD_COLS - col))
            time.sleep(interval)
            lcd.cursor_pos = (row, col)
            lcd.write_string(" " * len(text))
            time.sleep(interval)
    else:
        print(f"Blinking (Simulated): {text}")

def lcd_dot_animation(row, col, duration=1, delay=0.2):
    """Displays a simple dot animation (e.g., ...)."""
    if lcd:
        dots = ["   ", ".  ", ".. ", "..."]
        start_time = time.time()
        while (time.time() - start_time) < duration:
            for i in range(len(dots)):
                lcd.cursor_pos = (row, col)
                lcd.write_string(dots[i])
                time.sleep(delay)
    else:
        print(f"Dot Animation (Simulated)")

def lcd_clear_line(row):
    """Clears a specific line on the LCD."""
    if lcd:
        lcd.cursor_pos = (row, 0)
        lcd.write_string(" " * LCD_COLS)

# --- Functions for Hardware Interaction ---

def capture_image():
    """
    Captures an image from the camera.
    """
    if cv2 and 'cap' in globals() and cap is not None and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame from camera. Simulating instead.")
            return f"image_of_{current_leaf_state}_leaf"
        # Apply a Gaussian blur to reduce noise and enhance color differences for better detection
        blurred_frame = cv2.GaussianBlur(frame, (5, 5), 0)
        return blurred_frame
    else:
        print(f"[{time.strftime('%H:%M:%S')}] Simulating camera capture...")
        return f"image_of_{current_leaf_state}_leaf"

def identify_leaf_state(image_data):
    """
    Identifies the leaf state (open/closed) using two-color contour analysis.
    This approach is more resilient to out-of-focus images and false positives.
    """
    print(f"[{time.strftime('%H:%M:%S')}] Analyzing image to identify leaf state...")
    display_status(f"Eyeing the Leaves...", f"Last Touch: {last_touch_time:.0f}s ago")
    lcd_dot_animation(0, LCD_COLS - 3, 1, 0.2)

    if isinstance(image_data, str):
        if "image_of_open_leaf" in image_data:
            return "open"
        elif "image_of_closed_leaf" in image_data:
            return "closed"
        return "unknown"

    if cv2:
        try:
            hsv = cv2.cvtColor(image_data, cv2.COLOR_BGR2HSV)

            # --- Define color ranges for both green leaves and brown/red pot/stem ---
            LOWER_GREEN = np.array([35, 40, 40])
            UPPER_GREEN = np.array([85, 255, 255])
            
            # Brown/Beige color range (for pot, soil, or dry stems) - TUNE THIS!
            LOWER_BROWN = np.array([5, 100, 20])
            UPPER_BROWN = np.array([25, 255, 200])

            # --- Create masks and find contours for both colors ---
            green_mask = cv2.inRange(hsv, LOWER_GREEN, UPPER_GREEN)
            brown_mask = cv2.inRange(hsv, LOWER_BROWN, UPPER_BROWN)

            green_contours, _ = cv2.findContours(green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            brown_contours, _ = cv2.findContours(brown_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # --- Calculate total area for each color ---
            total_green_area = sum(cv2.contourArea(c) for c in green_contours)
            total_brown_area = sum(cv2.contourArea(c) for c in brown_contours)

            # --- Define decision thresholds (ADJUST THESE VALUES) ---
            GREEN_OPEN_THRESHOLD = 5000
            GREEN_CLOSED_THRESHOLD = 1500
            BROWN_AREA_THRESHOLD = 2000

            print(f"  Detected Green Area: {total_green_area:.2f}, Brown Area: {total_brown_area:.2f}")

            # --- Logic to determine state based on combined areas ---
            if total_green_area > GREEN_OPEN_THRESHOLD:
                print("  State: OPEN (High green area detected)")
                return "open"
            
            elif total_green_area < GREEN_CLOSED_THRESHOLD and total_brown_area > BROWN_AREA_THRESHOLD:
                print("  State: CLOSED (Low green area, high brown area detected)")
                return "closed"
            
            else:
                print("  State: UNKNOWN (Unable to determine state based on areas)")
                return "unknown"

        except Exception as e:
            print(f"Error during OpenCV image processing: {e}. Returning 'unknown'.")
            return "unknown"
    else:
        print("Warning: OpenCV not found. Image detection will rely on simulation.")
        return "unknown"


def control_motor(action):
    """
    Controls the motor to touch the plant.
    """
    global last_motor_trigger_time, current_leaf_state

    if action == "touch":
        print(f"[{time.strftime('%H:%M:%S')}] Motor Action: Triggered.")
        display_status(f"Aha! A Touch!", "Initiating Sweep...")
        lcd_blink_text("SWEEP!", 1, 0, 1, 0.2)
        last_motor_trigger_time = time.time()

        if GPIO and pwm is not None:
            print(f"    Actuating servo motor for a slow 180-degree sweep.")
            steps = 50
            step_delay = SERVO_SWEEP_DURATION / (steps * 2)

            for i in range(steps + 1):
                dc = SERVO_START_ANGLE_DC + (SERVO_END_ANGLE_DC - SERVO_START_ANGLE_DC) * i / steps
                pwm.ChangeDutyCycle(dc)
                time.sleep(step_delay)

            time.sleep(SERVO_HOLD_TIME)

            for i in range(steps + 1):
                dc = SERVO_END_ANGLE_DC - (SERVO_END_ANGLE_DC - SERVO_START_ANGLE_DC) * i / steps
                pwm.ChangeDutyCycle(dc)
                time.sleep(step_delay)

            print(f"    Servo completed slow sweep.")
        else:
            print("    Simulated motor action.")
            current_leaf_state = 'closed'
            time.sleep(1)

    elif action == "retract":
        print(f"[{time.strftime('%H:%M:%S')}] Motor Action: Retract.")
        display_status(f"Retracting...", "")
        if GPIO and pwm is not None:
            pwm.ChangeDutyCycle(SERVO_START_ANGLE_DC)
            time.sleep(SERVO_MOVE_TIME)
            print(f"    Servo ensured to be in start position.")

def simulate_plant_reopening():
    """
    Simulates the Mimosa pudica plant reopening its leaves after being touched.
    """
    global current_leaf_state, last_touch_time

    if current_leaf_state == 'closed' and last_touch_time != 0:
        time_since_last_touch = time.time() - last_touch_time
        reopen_time = random.uniform(REOPEN_DELAY_MIN, REOPEN_DELAY_MAX)

        if time_since_last_touch >= reopen_time:
            current_leaf_state = 'open'
            print(f"[{time.strftime('%H:%M:%S')}] (Simulated) Plant leaves would have reopened after {time_since_last_touch:.2f} seconds.")
            last_touch_time = 0

def main_loop():
    """
    The main control loop for the Mimosa Pudica habituation experiment.
    """
    global pre_habituation_touch_count, post_habituation_touch_count, last_touch_time, is_habituated, habituation_start_time, current_leaf_state, cap, last_motor_trigger_time
    global GPIO, lcd
    global is_plant_habituated_by_detection, consecutive_no_closure_count
    global MOTOR_SERVO_PIN, pwm

    print("--- Mimosa Pudica Habituation Software (Full System) Started ---")
    print(f"Hardware Detected: Raspberry Pi 4 Model B (4GB RAM), Intex IT-305WC USB 2.0 Webcam")
    print(f"Motor Type: Tower Pro SG90 Micro Servo 9g")
    print(f"Habituation Threshold: {HABITUATION_THRESHOLD} touches (for initial tracking)")
    print(f"Habituation Detection Count: {HABITUATION_DETECTION_COUNT} (consecutive failures to close)")
    print(f"Post-Touch Check Delay: {POST_TOUCH_CHECK_DELAY} seconds")
    print(f"Plant Reopen Delay: {REOPEN_DELAY_MIN}-{REOPEN_DELAY_MAX} seconds")
    print(f"Check Interval: {CHECK_INTERVAL} seconds")
    print(f"Habituation Reset Delay: {HABITUATION_RESET_DELAY} seconds")
    print(f"Minimum Touch Interval: {MIN_TOUCH_INTERVAL} seconds\n")

    current_leaf_state = 'open'
    last_touch_time = time.time()
    last_motor_trigger_time = 0
    touches_to_habituate = 0

    # --- Hardware Initialization ---
    if GPIO and CharLCD:
        try:
            GPIO.setmode(GPIO.BCM)
            lcd = CharLCD(pin_rs=LCD_RS, pin_e=LCD_E,
                          pins_data=[LCD_D4, LCD_D5, LCD_D6, LCD_D7],
                          numbering_mode=GPIO.BCM, cols=LCD_COLS, rows=LCD_ROWS)
            lcd.clear()
            lcd.cursor_pos = (0, 0)
            lcd_scroll_text('System Booting...', 0, 0.1)
            print("Parallel LCD Display initialized successfully using RPLCD.")
            print("NOTE: Adjust potentiometer for contrast.")
        except Exception as e:
            print(f"Error initializing Parallel LCD Display: {e}. LCD output will be simulated in console.")
            display_status("LCD Init Error!", "Check Wiring/Potentiometer")
            lcd = None
            if GPIO:
                GPIO.cleanup()
    else:
        print("Parallel LCD Display not initialized. LCD output will be simulated in console.")
        display_status("No Parallel LCD!", "Simulating...")
    time.sleep(2)

    if cv2:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open Intex IT-305WC camera. Please check connection. Running camera in simulation mode.")
            display_status("Camera Error!", "Simulating...")
            cap = None
        else:
            print("Intex IT-305WC USB Camera initialized successfully.")
            display_status("Camera Ready!", "Using color detection.")
        time.sleep(2)
    else:
        display_status("No Camera/OpenCV!", "Simulating...")
        time.sleep(2)

    if GPIO:
        try:
            # GPIO setup already done for LCD, no need to repeat
            MOTOR_SERVO_PIN = 12
            GPIO.setup(MOTOR_SERVO_PIN, GPIO.OUT)
            pwm = GPIO.PWM(MOTOR_SERVO_PIN, 50)
            pwm.start(SERVO_START_ANGLE_DC)
            print(f"Tower Pro SG90 Servo initialized on GPIO {MOTOR_SERVO_PIN}.")
            print(f"IMPORTANT: Connect servo's VCC to External 5V, GND to External 5V GND, and External GND to Pi GND.")
            display_status("Servo Ready!", f"GPIO:{MOTOR_SERVO_PIN}")
            time.sleep(1)
        except RuntimeError as e:
            print(f"Error initializing RPi.GPIO for Servo: {e}. Ensure script is run with sudo.")
            display_status("GPIO Error!", "Servo Disabled")
            GPIO.cleanup()
            GPIO = None
    else:
        display_status("No GPIO!", "Servo Simulated")
        time.sleep(1)

    try:
        while True:
            if is_plant_habituated_by_detection and (time.time() - habituation_start_time) > HABITUATION_RESET_DELAY:
                is_habituated = False
                is_plant_habituated_by_detection = False
                pre_habituation_touch_count = 0
                post_habituation_touch_count = 0
                consecutive_no_closure_count = 0
                habituation_start_time = 0
                touches_to_habituate = 0
                print(f"[{time.strftime('%H:%M:%S')}] --- Plant habituation has reset. It may now respond to touches again. ---")
                lcd_scroll_text("Memory Wiped!", 0, 0.1)
                display_status("Fresh Start!", "Ready to Respond")
                time.sleep(2)

            simulate_plant_reopening()

            captured_image = capture_image()
            leaf_state = identify_leaf_state(captured_image)

            status_line_1 = f"Pre-Hab: {pre_habituation_touch_count}/{HABITUATION_THRESHOLD}"
            status_line_2 = f"Post-Hab: {post_habituation_touch_count}"
            status_line_3 = ""

            if is_plant_habituated_by_detection:
                status_line_3 = "Status: HABITUATED!"
            else:
                status_line_3 = "Status: RESPONSIVE"

            print(f"[{time.strftime('%H:%M:%S')}] Detected LEAF state: {leaf_state.upper()}")

            if leaf_state == "open":
                if (time.time() - last_motor_trigger_time) >= MIN_TOUCH_INTERVAL:
                    print(f"[{time.strftime('%H:%M:%S')}] OPEN LEAF detected. Triggering motor...")
                    control_motor("touch")
                    last_touch_time = time.time()

                    time.sleep(POST_TOUCH_CHECK_DELAY)
                    post_touch_image = capture_image()
                    post_touch_state = identify_leaf_state(post_touch_image)
                    print(f"[{time.strftime('%H:%M:%S')}] Post-touch check: Detected {post_touch_state.upper()}")

                    if post_touch_state == "open":
                        consecutive_no_closure_count += 1
                        print(f"[{time.strftime('%H:%M:%S')}] Plant did NOT close. Consecutive failures: {consecutive_no_closure_count}/{HABITUATION_DETECTION_COUNT}")
                        if consecutive_no_closure_count >= HABITUATION_DETECTION_COUNT:
                            if not is_plant_habituated_by_detection:
                                is_plant_habituated_by_detection = True
                                habituation_start_time = time.time()
                                touches_to_habituate = pre_habituation_touch_count + 1
                                print(f"[{time.strftime('%H:%M:%S')}] *** Plant INFERRED AS HABITUATED after {touches_to_habituate} touches! ***")
                                lcd_blink_text("HABITUATED!", 2, 0, 3, 0.3)
                                display_status(f"I've learned, human!", status_line_1, status_line_2, f"It only took {touches_to_habituate} touches! :)")
                            else:
                                display_status(f"Still ignoring!", status_line_1, status_line_2, "HABITUATED!")
                        else:
                            display_status(f"Trying to close!", status_line_1, status_line_2, f"No Close: {consecutive_no_closure_count}")
                    else:
                        consecutive_no_closure_count = 0
                        print(f"[{time.strftime('%H:%M:%S')}] Plant closed. Consecutive failures reset.")
                        display_status(f"Ouch! That stings!", status_line_1, status_line_2, "Closed OK.")

                    if not is_plant_habituated_by_detection:
                        pre_habituation_touch_count += 1
                    else:
                        post_habituation_touch_count += 1
                else:
                    time_until_next_touch = MIN_TOUCH_INTERVAL - (time.time() - last_motor_trigger_time)
                    print(f"[{time.strftime('%H:%M:%S')}] OPEN LEAF detected, but minimum touch interval not met. Waiting {time_until_next_touch:.1f}s.")
                    display_status(f"Open! But cooling...", status_line_1, status_line_2, f"Next Touch: {time_until_next_touch:.1f}s")

            elif leaf_state == "closed":
                print(f"[{time.strftime('%H:%M:%S')}] CLOSED LEAF detected. No action needed.")
                display_status(f"Leaves are closed!", status_line_1, status_line_2, status_line_3)
            else:
                print(f"[{time.strftime('%H:%M:%S')}] Could not determine LEAF state. Retrying...")
                display_status(f"Where's the plant?", status_line_1, status_line_2, status_line_3)

            current_time_str = time.strftime('%H:%M:%S')
            if not is_plant_habituated_by_detection:
                if pre_habituation_touch_count == 0:
                    display_status(f"Mimosa is learning!", f"Time: {current_time_str}", "Ready to detect!", "Let's learn together!")
                elif pre_habituation_touch_count < HABITUATION_THRESHOLD:
                    display_status(f"Detecting... {current_time_str}", f"Touches: {pre_habituation_touch_count}/{HABITUATION_THRESHOLD}", "Plant is RESPONSIVE!", "Waiting for touch...")
                else:
                    display_status(f"Detecting... {current_time_str}", f"Touches: {pre_habituation_touch_count}/{HABITUATION_THRESHOLD}", "Almost there...!", "Keep touching!")
            else:
                display_status(f"HABITUATED! {current_time_str}", f"Initial Touches: {touches_to_habituate}", f"Post-Hab Touches: {post_habituation_touch_count}", "I'm ignoring you! :)")

            time.sleep(CHECK_INTERVAL)

    except KeyboardInterrupt:
        print("\n--- Mimosa Habituation Test Ended by User ---")
        display_status("Test Ended.", "Goodbye!", "Thanks for playing!", "See you soon! :)")
        time.sleep(2)
    finally:
        # --- Corrected Hardware Cleanup Order ---
        if lcd:
            try:
                lcd.clear()
                print("Parallel LCD Display cleared.")
            except Exception as e:
                print(f"Error clearing LCD: {e}. GPIO may already be cleaned up.")
        if cv2 and 'cap' in globals() and cap is not None:
            cap.release()
            print("USB Camera released.")
        if GPIO:
            if pwm is not None:
                pwm.stop()
            GPIO.cleanup()
            print("Raspberry Pi GPIO cleaned up.")
            
if __name__ == "__main__":
    main_loop()