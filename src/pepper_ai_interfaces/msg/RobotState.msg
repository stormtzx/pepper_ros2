# File: qi_unipa_2_interfaces/msg/RobotState.msg

# Timestamp di quando i dati sono stati acquisiti
string timestamp

# === IMU DATA ===
float32 imu_accel_x
float32 imu_accel_y
float32 imu_accel_z
float32 imu_gyro_x
float32 imu_gyro_y
float32 imu_gyro_z
float32 imu_angle_x
float32 imu_angle_y

# === BATTERY DATA ===
float32 battery_charge_percent
float32 battery_current_ampere
float32 battery_temperature
bool battery_charging

# === POSITION DATA ===
float32 position_x
float32 position_y
float32 position_theta

# === SONAR DATA ===
float32 front_sonar
float32 back_sonar

# === BUMPER DATA ===
float32 right_bumper
float32 left_bumper
float32 back_bumper

# === HANDTOUCH DATA ===
float32 right_hand_touch
float32 left_hand_touch

# === HEADTOUCH DATA ===
float32 front_head_touch
float32 middle_head_touch
float32 rear_head_touch

# === JOINT DATA (Opzionale) ===
float32[] joint_angles
float32[] joint_velocities