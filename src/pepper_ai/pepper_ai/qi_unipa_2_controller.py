import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String
from rclpy.action import ActionClient
from qi_unipa_2_interfaces.srv import SetState, SetPosture, SetJointAngles, SetHand, GetPosition, GetImage, GetEmotion, GetCameraCoordinates, GetTrackedSubjectCoordinates, PlayAnimation, StartTracking, StopTracking
from qi_unipa_2_interfaces.action import Moving, Walking, Browsing, Navigating
from qi_unipa_2_interfaces.msg import Sonar, Bumper, Battery, HandTouch, HeadTouch, IMU, Infrared, TrackingState, UserData, TestData
from pepper_ai_interfaces.msg import RobotState
from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import Image
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from cv_bridge import CvBridge
import cv2
import numpy as np
import base64
import os
from datetime import datetime, timedelta
import json
from langchain_neo4j import Neo4jGraph
from rclpy.executors import SingleThreadedExecutor



# Interfaccia per inviare comandi a tutti i nodi del package qi_unipa_2 
# vengono istanziati qui i client per action, service e topic subscriber/publisher


class RobotController:
    def __init__(self, node: Node):
        self.node = node
        self.logger = node.get_logger()

        
        # Imposta le variabili di ambiente per Neo4j
        os.environ["NEO4J_URI"] = "bolt://127.0.0.1:7687"
        os.environ["NEO4J_USERNAME"] = "neo4j"
        os.environ["NEO4J_PASSWORD"] = "12345678"
        
        # Tenta di connettersi a Neo4j
        try:
            self.graph = Neo4jGraph()
            self.neo4j_available = True
            self.logger.info(f"[QU2_CONTROLLER] Neo4j connesso con successo")
        except Exception as e:
            self.logger.info(f"[QU2_CONTROLLER] Warning: Neo4j non disponibile: {e}")
            self.neo4j_available = False
            self.graph = None
        

        # Variabili per logging periodico
        self.last_battery_log = datetime.now()
        self.last_imu_log = datetime.now()
        self.log_interval = timedelta(seconds=5)  # Log ogni 5 secondi
        

        #Timer per pubblicare RobotState periodicamente
        self.last_robot_state_publish = datetime.now()
        self.robot_state_publish_interval = timedelta(milliseconds=500)  # Pubblica ogni 500ms

        
        # Creazione Utils
        qos_reliable_1 = self.get_QoS('reliable', 1)
        qos_best_effort_10 = self.get_QoS('best_effort', 10)


        # === ACTION CLIENTS ===
        self.moving_client = ActionClient(node, Moving, '/pepper/actions/moving')
        self.navigating_client = ActionClient(node, Navigating, '/pepper/actions/navigating')
        self.browsing_client = ActionClient(node, Browsing, '/pepper/actions/browsing')
        self.walking_client = ActionClient(node, Walking, '/pepper/actions/walking')
        # NB: Il talking è un action integrata nell'agent
        


        # === SERVICE CLIENTS ===
        self.set_state_client = node.create_client(SetState, '/pepper/services/set_state')
        while not self.set_state_client.wait_for_service(timeout_sec=1.0):
            self.logger.info('[QU2_CONTROLLER]Waiting for service /pepper/services/set_state...')



        self.set_joint_angles_client = node.create_client(SetJointAngles, '/pepper/services/set_joint_angles')
        while not self.set_joint_angles_client.wait_for_service(timeout_sec=1.0):
            self.logger.info('[QU2_CONTROLLER]Waiting for service /pepper/services/set_joint_angles...')



        self.set_posture_client = node.create_client(SetPosture, '/pepper/services/set_posture')
        while not self.set_posture_client.wait_for_service(timeout_sec=1.0):
            self.logger.info('[QU2_CONTROLLER]Waiting for service /pepper/services/set_posture...')


                    
        self.start_tracking_client = node.create_client(StartTracking, '/pepper/services/start_tracking')
        while not self.start_tracking_client.wait_for_service(timeout_sec=1.0):
            self.logger.info('[QU2_CONTROLLER] Waiting for service /pepper/services/start_tracking...')



        self.stop_tracking_client = node.create_client(StopTracking, '/pepper/services/stop_tracking')
        while not self.stop_tracking_client.wait_for_service(timeout_sec=1.0):
            self.logger.info('[QU2_CONTROLLER] Waiting for service /pepper/services/stop_tracking...')
            


        self.set_hand_client = node.create_client(SetHand, '/pepper/services/set_hand')
        while not self.set_hand_client.wait_for_service(timeout_sec=1.0):
            self.logger.info('[QU2_CONTROLLER]Waiting for service /pepper/services/set_hand...')



        self.get_position_client = node.create_client(GetPosition, '/pepper/services/get_position')
        while not self.get_position_client.wait_for_service(timeout_sec=1.0):
            self.logger.info('[QU2_CONTROLLER]Waiting for service /pepper/services/get_position...')



        self.get_image_client = node.create_client(GetImage, '/pepper/services/get_image')
        while not self.get_image_client.wait_for_service(timeout_sec=1.0):
            self.logger.info('[QU2_CONTROLLER]Waiting for service /pepper/services/get_image...')



        self.get_emotion_client = node.create_client(GetEmotion, '/pepper/services/get_emotion')
        while not self.get_emotion_client.wait_for_service(timeout_sec=1.0):
            self.logger.info('[QU2_CONTROLLER]Waiting for service /pepper/services/get_emotion...')



        self.get_camera_coordinates_client = node.create_client(GetCameraCoordinates, '/pepper/services/get_camera_coordinates')
        while not self.get_camera_coordinates_client.wait_for_service(timeout_sec=1.0):
            self.logger.info('[QU2_CONTROLLER]Waiting for service /pepper/services/get_camera_coordinates...')


        # Viene utilizzato solo questo servizio per il tracking
        self.get_tracked_subject_coordinates_client = node.create_client(GetTrackedSubjectCoordinates, '/pepper/services/get_tracked_subject_coordinates')
        while not self.get_tracked_subject_coordinates_client.wait_for_service(timeout_sec=1.0):
            self.logger.info('[QU2_CONTROLLER]Waiting for service /pepper/services/get_tracked_subject_coordinates...')



        self.play_animation_client = node.create_client(PlayAnimation, '/pepper/services/play_animation')
        while not self.play_animation_client.wait_for_service(timeout_sec=1.0):
            self.logger.info('[QU2_CONTROLLER]Waiting for service /pepper/services/play_animation...')



        # === TOPIC SUBSCRIBERS + STATE VARIABLES ===
        self.bridge = CvBridge()  # Per convertire tra ROS Image e OpenCV Image
        self.latest_video_frame = None

        
            
        self.logger.info("[QU2_CONTROLLER] Subscription a /pepper/topics/test_data completata")

        
        # Video feed
        self.video_sub = self.node.create_subscription(
            Image, 
            '/pepper/topics/video_feed',  # Topic video
            self.video_handler, 
            10
        )

        self.tracking_state_sub = node.create_subscription(
            TrackingState,
            '/pepper/topics/tracking_state',
            self.tracking_state_handler,
            10
        )

        self.tracking_state = False  # Variabile per memorizzare stato del tracking, se attivo o meno (gestito dalla callback)


        # STT transcription
        self.latest_transcription = {
            'text': None,
            'timestamp': None
        }        
        

        '''
        self.stt_sub = self.node.create_subscription(
            String, 
            '/pepper/topics/transcription',  # Topic trascrizioni
            self.stt_handler, 
            10
        )'''
        
        # Sonar sensors
        self.latest_sonar = {
            'front_sonar': 0.5,
            'back_sonar': 0.5
        }
        
        self.sonar_sub = self.node.create_subscription(
            Sonar, 
            '/pepper/topics/sonar',  # Topic sonar
            self.sonar_handler, 
            qos_best_effort_10
        )

        # Bumper sensors
        self.latest_bumper = {
            'left_bumper': False,
            'right_bumper': False,
            'back_bumper': False
        }


        self.bumper_sub = self.node.create_subscription(
            Bumper, 
            '/pepper/topics/bumper',  # Topic bumper
            self.bumper_handler, 
            qos_best_effort_10
                )
        


        # Battery status
        self.latest_battery = {
            'charge_percent': "75.0",
            'current_ampere': "1.2",
            'temperature': "30.5",
            'charging': False
        }


        self.battery_sub = self.node.create_subscription(Battery, '/pepper/topics/battery', self.battery_handler, qos_best_effort_10)



        # Hand touch sensors
        self.latest_hand_touch = {
            'left_hand': 0.0,
            'right_hand': 0.0
        }
        self.hand_touch_sub = self.node.create_subscription(HandTouch, '/pepper/topics/hand_touch', self.hand_touch_handler, qos_best_effort_10)


        # Head touch sensors
        self.latest_head_touch = {
            'front': 0.0,
            'middle': 0.0,
            'rear': 0.0
        }
        
        self.head_touch_sub = self.node.create_subscription(HeadTouch, '/pepper/topics/head_touch', self.head_touch_handler, qos_best_effort_10)
        


        # IMU sensor
        self.latest_imu = {
            'accel_x': 0.0,      # No accelerazione laterale
            'accel_y': 0.0,      # No accelerazione forward
            'accel_z': 9.81,     # Gravità terrestre (accelerometro legge gravità)
            'gyro_x': 0.0,       # No rotazione roll
            'gyro_y': 0.0,       # No rotazione pitch
            'gyro_z': 0.0,       # No rotazione yaw
            'angle_x': 0.0,      # Roll = 0 (dritto)
            'angle_y': 0.0       # Pitch = 0 (dritto)
        }


        self.imu_sub = self.node.create_subscription(IMU, '/pepper/topics/imu', self.imu_handler, qos_best_effort_10)



        # Tracked subject coordinates
        self.latest_tracked_subject_data = {
            'x': 0.5,
            'y': 0.0,
            'z': 1.0,
            'theta': 0.0,
            'target': '',
            'distance':0.0
        }

        self.latest_position = {
            'x': 0.0,
            'y': 0.0,
            'theta': 0.0
        }
                
        '''        
        # Timer per aggiornare position ogni 2 secondi
        self.position_update_timer = self.node.create_timer(
            5.0,  # Ogni 5 secondi
            self.update_position
        )'''


          #  Publisher per notifiche all'LLM di avvenuti aggiornamenti sul DB neo4j
        self.db_notification_pub = self.node.create_publisher(
            String,
            '/pepper/topics/db_update_notification',
            10
        )


        self.robot_state_pub = self.node.create_publisher(
        RobotState,
        '/pepper/topics/robot_state',
        QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        )
        
        self.latest_robot_state = RobotState()  # Dict vuoto iniziale

        # Subscription a robot_state (per ricevere dati pubblicati)
        self.robot_state_sub = self.node.create_subscription(
            RobotState,
            '/pepper/topics/robot_state',
            self.robot_state_callback,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        )








    # Funzione di utility per allineare i livelli di Quality of service fissati in topic e service nel package qi_unipa_2
    
    def get_QoS(self, reliability_type='reliable', qos_depth=10):
        qos = QoSProfile(depth=qos_depth)
        qos.history = HistoryPolicy.KEEP_LAST
  
        if reliability_type.lower() == 'reliable':
            qos.reliability = ReliabilityPolicy.RELIABLE
        elif reliability_type.lower() == 'best_effort':
            qos.reliability = ReliabilityPolicy.BEST_EFFORT 
        else:
            raise ValueError("Tipo di affidabilità QoS sconosciuto: scegliere 'reliable' o 'best_effort'")


        return qos
    

    
    # ========================================
    # === GETTER PER STATO COMPLETO ===
    # ========================================

    def get_robot_state(self) -> dict:
        """
        RITORNA TUTTI I DATI DEL ROBOT IN UN UNICO DICT
        Usabile dall'LLM per ottenere lo stato completo
        """
        return {
            'timestamp': datetime.now().isoformat(),
            'imu': self.get_imu_data(),
            'battery': self.get_battery_data(),
            'position': self.call_get_position(),
            'sonar': self.get_sonar_data(),
            'bumper': self.get_bumper_data(),
            'hand_touch': self.get_hand_touch_data(),
            'head_touch': self.get_head_touch_data()
        }
    

    def robot_state_callback(self, msg: RobotState):
        """ Callback che riceve l'aggiornamento dello stato robot"""
        self.latest_robot_state = msg
   


    # ========================================
    # === FUNZIONE CENTRALIZZATA PER PUBLISH ===
    # ========================================

    def publish_robot_state(self):
        """
         FUNZIONE CENTRALIZZATA
        Raccoglie TUTTI i dati dai dict locali e pubblica nel topic unificato RobotState
        Chiamata da tutti gli handler quando nuovi dati arrivano
        """
        now = datetime.now()
        if (now - self.last_robot_state_publish) < self.robot_state_publish_interval:
            return  # Non pubblicare se l'intervallo non è passato

        try:
            msg = RobotState()
            msg.timestamp = datetime.now().isoformat()

            # === IMU DATA ===
            msg.imu_accel_x = float(self.latest_imu['accel_x'])
            msg.imu_accel_y = float(self.latest_imu['accel_y'])
            msg.imu_accel_z = float(self.latest_imu['accel_z'])
            msg.imu_gyro_x = float(self.latest_imu['gyro_x'])
            msg.imu_gyro_y = float(self.latest_imu['gyro_y'])
            msg.imu_gyro_z = float(self.latest_imu['gyro_z'])
            msg.imu_angle_x = float(self.latest_imu['angle_x'])
            msg.imu_angle_y = float(self.latest_imu['angle_y'])

            # === BATTERY DATA ===
            msg.battery_charge_percent = float(self.latest_battery['charge_percent'])
            msg.battery_current_ampere = float(self.latest_battery['current_ampere'])
            msg.battery_temperature = float(self.latest_battery['temperature'])
            msg.battery_charging = bool(self.latest_battery['charging'])
            ''' #ATTENZIONE: NON UTILIZZARE POSITION DATA COME SERVICE CALL ALL'INTERNO DI QUESTA FUNZIONE PERCHÈ GENERA DEADLOCK
            # === POSITION DATA ===  (nb: viene aggiornata qui tramite chiamata allo stesso servizio qui presente)
            position = self.call_get_position()
            if position:
                msg.position_x = float(position['x'])
                msg.position_y = float(position['y'])
                msg.position_theta = float(position['theta'])
                self.latest_position = position  # ← AGGIORNA ANCHE CACHE!
            else:
                # Fallback cache
                msg.position_x = float(self.latest_position['x'])
                msg.position_y = float(self.latest_position['y'])
                msg.position_theta = float(self.latest_position['theta'])
            '''
            # === SONAR DATA ===
            msg.front_sonar = float(self.latest_sonar['front_sonar'])
            msg.back_sonar = float(self.latest_sonar['back_sonar'])

            # === BUMPER DATA ===
            msg.right_bumper = float(self.latest_bumper['right_bumper'])
            msg.left_bumper = float(self.latest_bumper['left_bumper'])
            msg.back_bumper = float(self.latest_bumper['back_bumper'])

            # === HANDTOUCH DATA ===
            msg.right_hand_touch = float(self.latest_hand_touch['right_hand'])
            msg.left_hand_touch = float(self.latest_hand_touch['left_hand'])

            # === HEADTOUCH DATA ===
            msg.front_head_touch = float(self.latest_head_touch['front'])
            msg.middle_head_touch = float(self.latest_head_touch['middle'])
            msg.rear_head_touch = float(self.latest_head_touch['rear'])

            # === JOINT DATA (opzionale - per ora vuoti) ===
            msg.joint_angles = []
            msg.joint_velocities = []

            #  PUBBLICA SUL TOPIC UNIFICATO
            self.robot_state_pub.publish(msg)
            self.last_robot_state_publish = now

            #  DEBUG: Scommentare la riga seguente per vedere i dati pubblicati
            # self.logger.info(f"[QU2_CONTROLLER]  RobotState pubblicato: battery={msg.battery_charge_percent:.1f}%, accel_z={msg.imu_accel_z:.2f}")

        except Exception as e:
            self.logger.error(f"[QU2_CONTROLLER]  Errore nella pubblicazione RobotState: {e}")



    def update_position(self):
        """Aggiorna la posizione del robot ogni N secondi"""
        position = self.call_get_position()
        if position:
            self.latest_position = position



    def send_moving_action(self, x, y, theta):
        """Invia l'action moving per far camminare Pepper (sincrono)"""
        if not self.moving_client.wait_for_server(timeout_sec=5.0):
            self.logger.warn("Action server /pepper/actions/moving non disponibile")
            return None
        
        goal_msg = Moving.Goal()
        goal_msg.x = x
        goal_msg.y = y
        goal_msg.theta = theta
        self.logger.info(f"[QU2_CONTROLLER] Invio action Moving a ({x:.2f}, {y:.2f}, {theta:.3f}rad)")
        
        # 1. SEND GOAL (spin_until OK)
        send_goal_future = self.moving_client.send_goal_async(goal_msg)
        rclpy.spin_until_future_complete(self.node, send_goal_future)
        goal_handle = send_goal_future.result()
        
        if not goal_handle.accepted:
            self.logger.warn("Action Moving rifiutato")
            return None
        
        self.logger.info("[QU2_CONTROLLER] Action Moving accettato!")
        
        # 2. GET RESULT (loop spin_once!)
        result_future = goal_handle.get_result_async()
        import time
        timeout = 60.0  # 1 minuto per moving
        start_time = time.time()
        
        while not result_future.done():
            rclpy.spin_once(self.node, timeout_sec=0.1)
            if time.time() - start_time > timeout:
                self.logger.error("Timeout Moving!")
                return None
        
        result = result_future.result()
        if result is None:
            self.logger.error("Nessun risultato Moving!")
            return None
        
        moving_result = result.result
        self.logger.info(f"[QU2_CONTROLLER] Moving COMPLETATO: {moving_result.success}")
        return moving_result




        

    def send_walking_action(self, x, y, theta, feedback_callback=None):
        """
        Invia l'action Walking con monitoring del feedback in tempo reale
        
        Args:
            x (float): Distanza avanti/indietro (metri)
            y (float): Movimento laterale (metri)
            theta (float): Rotazione iniziale (radianti)
            feedback_callback: Funzione opzionale chiamata ad ogni feedback
                            Signature: callback(feedback_msg)
        
        Returns:
            Walking.Result o None se fallito
            Result contiene:
            - success (bool): True se raggiunto target (≥80%)
            - reason (str): "reached", "obstacle_blocked", "timeout", "error", "incomplete"
            - distance_covered (float): Distanza percorsa
            - obstacles_detected (int): Numero ostacoli rilevati
            - recovery_attempts (int): Numero tentativi evasione
        """
        if not self.walking_client.wait_for_server(timeout_sec=5.0):
            self.logger.warn("Action server /pepper/actions/walking non disponibile")
            return None
        
        goal_msg = Walking.Goal()
        goal_msg.x = x
        goal_msg.y = y
        goal_msg.theta = theta
        
        self.logger.info(
            f"[QU2_CONTROLLER] Invio action Walking a ({x:.2f}, {y:.2f}, theta={theta:.3f}rad)"
        )
        
        # Callback interna per logging feedback
        def _internal_feedback_callback(feedback_msg):
            fb = feedback_msg.feedback
            self.logger.info(
                f"[WALKING FEEDBACK] Status: {fb.current_status} | "
                f"Distance: {fb.distance_covered:.2f}m / {fb.remaining_distance:.2f}m | "
                f"Sonar: {fb.front_sonar_distance:.2f}m | "
                f"Obstacles: {fb.obstacles_detected} | "
                f"Elapsed: {fb.elapsed_time:.1f}s"
            )
            # Chiama callback custom se fornito
            if feedback_callback:
                feedback_callback(fb)
        
        # Invia goal con feedback callback
        send_goal_future = self.walking_client.send_goal_async(
            goal_msg,
            feedback_callback=_internal_feedback_callback
        )
        rclpy.spin_until_future_complete(self.node, send_goal_future)
        goal_handle = send_goal_future.result()
        
        if not goal_handle.accepted:
            self.logger.warn("Action Walking rifiutato")
            return None
        
        self.logger.info("[QU2_CONTROLLER] Action Walking accettato, in esecuzione...")
        
        # Attende risultato
        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self.node, result_future)
        
        result = result_future.result()
        if result is None:
            self.logger.error("Nessun risultato dall'action Walking")
            return None
        
        walking_result = result.result
        self.logger.info(
            f"[QU2_CONTROLLER] Walking completato: {walking_result.success} "
            f"({walking_result.reason})"
        )
        
        return walking_result 




    def send_navigating_action(self, target_x, target_y, use_map=False, map_name=""):
        """Invia l'action Navigating per navigazione autonoma con obstacle avoidance (sincrono)"""
        
        # ========== RECUPERA LA POSIZIONE ATTUALE DEL ROBOT IN AUTOMATICO ==========
        try:
            robot_pose = self.call_get_position()
            if robot_pose is None:
                self.logger.error("Impossibile ottenere la posizione del robot")
                return None
            
            self.logger.info(
                f" Posizione robot: x={robot_pose.x:.2f}, y={robot_pose.y:.2f}, theta={robot_pose.theta:.2f}"
            )
        except Exception as e:
            self.logger.error(f"Errore recupero posizione: {e}")
            return None
        
        # ========== INVIA IL NAVIGATING ==========
        if not self.navigating_client.wait_for_server(timeout_sec=5.0):
            self.logger.warn("Action server /pepper/actions/navigating non disponibile")
            return None
        
        goal_msg = Navigating.Goal()
        goal_msg.target_x = target_x
        goal_msg.target_y = target_y
        goal_msg.use_map = use_map
        goal_msg.map_name = map_name
        self.logger.info(
            f" Invio action Navigating a ({target_x}, {target_y}), use_map={use_map}"
        )
        
        # Invia il goal
        send_goal_future = self.navigating_client.send_goal_async(goal_msg)
        rclpy.spin_until_future_complete(self.node, send_goal_future)
        goal_handle = send_goal_future.result()
        
        if not goal_handle.accepted:
            self.logger.warn("Action Navigating rifiutato")
            return None
        
        self.logger.info(f"[QU2_CONTROLLER]Action Navigating accettato")
        
        # Attende il risultato
        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self.node, result_future)
        
        result = result_future.result()
        if result is None:
            self.logger.error("Nessun risultato dall'action Navigating")
            return None
        
        return result.result



    def send_browsing_action(self, html_page: str, use_tablet: bool = False, wait_for_data: bool = True, timeout: float = 120.0):
        """
        Invia action Browsing per caricare una pagina sul tablet o browser mock (sincrono)
        
        Args:
            html_page: Nome della pagina HTML da caricare
            use_tablet: Se True, carica sul tablet Pepper; se False su browser locale (mock)
            wait_for_data: Se True, attende il completamento del form; se False ritorna subito con URL
            timeout: Timeout in secondi (default 120.0)
        
        Returns:
            dict con chiavi:
                - success: bool
                - form_data_json: str (JSON con dati form o {"page_url": url})
                - page_url: str (URL della pagina caricata)
        """
        if not self.browsing_client.wait_for_server(timeout_sec=2.0):
            self.logger.warn("Action server /pepper/actions/browsing non disponibile")
            return {
                "success": False,
                "form_data_json": "{}",
                "page_url": ""
            }
        
        goal_msg = Browsing.Goal()
        goal_msg.html_page = html_page
        goal_msg.use_tablet = use_tablet
        goal_msg.wait_for_data = wait_for_data
        goal_msg.timeout = timeout
        
        self.logger.info(
            f"Invio action Browsing: page='{html_page}', use_tablet={use_tablet}, "
            f"wait_for_data={wait_for_data}, timeout={timeout}s"
        )
        
        try:
            # Invia il goal
            send_goal_future = self.browsing_client.send_goal_async(goal_msg)
            rclpy.spin_until_future_complete(self.node, send_goal_future)
            goal_handle = send_goal_future.result()
            
            if not goal_handle.accepted:
                self.logger.warn("Action Browsing rifiutato")
                return {
                    "success": False,
                    "form_data_json": "{}",
                    "page_url": ""
                }
            
            self.logger.info(f"[QU2_CONTROLLER]Action Browsing accettato")
            
            # Attendi il risultato senza sottoscrivere ai feedback
            result_future = goal_handle.get_result_async()
            rclpy.spin_until_future_complete(self.node, result_future)
            
            result_msg = result_future.result()
            if result_msg is None:
                self.logger.error("Nessun risultato dall'action Browsing")
                return {
                    "success": False,
                    "form_data_json": "{}",
                    "page_url": ""
                }
            
            result = result_msg.result
            
            # Estrai URL dai dati form (se presente)
            try:
                form_data = json.loads(result.form_data_json)
                page_url = form_data.get("page_url", "")
            except:
                page_url = ""
            
            response = {
                "success": result.success,
                "form_data_json": result.form_data_json,
                "page_url": page_url
            }
            
            if result.success:
                self.logger.info(
                    f" Action Browsing completato con successo"
                )
                if wait_for_data:
                    try:
                        data_keys = list(json.loads(result.form_data_json).keys())
                        self.logger.info(f"[QU2_CONTROLLER]   Dati raccolti: {data_keys}")
                    except:
                        pass
                else:
                    self.logger.info(
                        f"   Pagina caricata (senza attesa dati): {page_url}"
                    )
            else:
                self.logger.error(f" Action Browsing fallito")
            
            return response
        
        except Exception as e:
            self.logger.error(f"Errore durante send_browsing_action: {str(e)}")
            return {
                "success": False,
                "form_data_json": "{}",
                "page_url": ""
            }


    # ========================================
    # === SERVICE CALLS ===
    # ========================================



    def call_set_state(self, state: float):
        """Chiama service SetState per cambiare stato tablet"""
        req = SetState.Request()
        req.state = state
        future = self.set_state_client.call_async(req)
        rclpy.spin_until_future_complete(self.node, future)
        if future.done():
            return future.result()
        return None

    

    def call_set_joint_angles(self, names, angles, speed):
        """Chiama service SetJointAngles per muovere articolazioni"""
        req = SetJointAngles.Request()
        req.names = names
        req.angles = angles
        req.speed = speed
        future = self.set_joint_angles_client.call_async(req)
        rclpy.spin_until_future_complete(self.node, future)
        if future.done():
            return future.result()
        return None



    def call_set_posture(self, posture_name: str, speed: float):
        """Chiama service SetPosture per assumere postura"""
        req = SetPosture.Request()
        req.posture_name = posture_name
        req.speed = speed
        future = self.set_posture_client.call_async(req)
        rclpy.spin_until_future_complete(self.node, future)
        if future.done():
            return future.result()
        return None



    def call_set_hand(self, hand: str, fun: int):
        """Chiama service SetHand per aprire/chiudere mano"""
        req = SetHand.Request()
        req.hand = hand
        req.fun = fun
        future = self.set_hand_client.call_async(req)
        rclpy.spin_until_future_complete(self.node, future)
        if future.done():
            return future.result()
        return None



    def call_get_position(self):
        """Chiama service GetPosition per ottenere posizione robot"""
        req = GetPosition.Request()
        future = self.get_position_client.call_async(req)
        rclpy.spin_until_future_complete(self.node, future)
        if future.done():
            return future.result()
        return None
     
    
    # Funzioni di utility per ottenere il client da passare ad altre funzioni tipo l'analyzeEnvironment
    def get_get_image_client(self):
        return self.get_image_client
    
    def get_get_position_client(self):
        return self.get_position_client

    def get_set_joint_client(self):
        return self.set_joint_angles_client
    #----------------------------------------




    def call_start_tracking(self, target_name="Face", distance=3.0):
        """
        Avvia tracking in modalità fire-and-forget (non bloccante).
        """
        import time
        
        req = StartTracking.Request()
        req.target_name = target_name
        req.distance = distance
        
        self.logger.info(f"[QU2_CONTROLLER]  Start tracking: {target_name}, dist={distance}m (fire-and-forget)")
        
        # Fire-and-forget: invia e ritorna subito
        self.start_tracking_client.call_async(req)
        
        #  SALVA TIMESTAMP per delay successivo
        self._last_tracking_start_time = time.time()
        
        return {
            'success': True,
            'message': f'Tracking {target_name} avviato',
            'active_target': target_name
        }


    def call_stop_tracking(self):
        """
        Ferma tracking in modalità fire-and-forget (non bloccante).
        
        Returns:
            dict: {'success': True, 'message': str}
        """
        req = StopTracking.Request()
        
        self.logger.info("[QU2_CONTROLLER]  Stop tracking (fire-and-forget)")
        
        # Fire-and-forget: invia e ritorna subito
        self.stop_tracking_client.call_async(req)
        
        return {
            'success': True,
            'message': 'Stop tracking inviato'
        }



    def call_get_emotion(self):
        """
        Chiama service per rilevare emozione persona davanti.
        Service gestisce tracking automaticamente (Face).
        
        Returns:
            dict: {
                'emotion': str,
                'confidence': float
            } o None se errore
        """
        req = GetEmotion.Request()
        
        self.logger.info("[QU2_CONTROLLER] Richiesta get_emotion")
        
        future = self.get_emotion_client.call_async(req)
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=10.0)
        
        if future.done():
            result = future.result()
            if result and result.emotion != "error":
                self.logger.info(
                    f" Emozione: {result.emotion} (confidence: {result.confidence:.2f})"
                )
                return {
                    'emotion': result.emotion,
                    'confidence': result.confidence
                }
            else:
                self.logger.error(
                    f" Errore rilevamento emozione: {result.emotion if result else 'Unknown'}"
                )
                return {
                    'emotion': 'error',
                    'confidence': 0.0
                }
        
        self.logger.error(" Timeout get_emotion service")
        return None


    def call_get_tracked_subject_coordinates(self):
        """
        Chiama service per ottenere coordinate persona tracciata.
        Service gestisce tracking automaticamente (People) se non attivo.
        
        Returns:
            dict: {
                'success': bool,
                'message': str,
                'x': float,          # Metri avanti (+) / dietro (-)
                'y': float,          # Metri sinistra (+) / destra (-)
                'z': float,          # Metri altezza
                'distance': float,   # Distanza euclidea
                'theta': float,      # Orientamento (radianti)
                'target_name': str,
                'frame': str         # "ROBOT"
            } o None se errore
        """
        import time
        
        #  DELAY PREVENTIVO: Aspetta se tracking appena avviato
        if hasattr(self, '_last_tracking_start_time'):
            elapsed = time.time() - self._last_tracking_start_time
            if elapsed < 2.0:
                wait_time = 2.0 - elapsed
                self.logger.info(f"⏳ Aspetto {wait_time:.1f}s per stabilizzazione tracking...")
                time.sleep(wait_time)
        
        req = GetTrackedSubjectCoordinates.Request()
        
        self.logger.info("[QU2_CONTROLLER] Richiesta get_tracked_subject_coordinates")
        
        future = self.get_tracked_subject_coordinates_client.call_async(req)
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=15.0)  #  Timeout aumentato
        
        if future.done():
            result = future.result()
            if result:
                if result.success:
                    # Aggiorna cache locale
                    self.latest_tracked_subject_data = {
                        'x': result.x,
                        'y': result.y,
                        'z': result.z,
                        'theta': result.theta,
                        'target': result.target_name,
                        'distance': result.distance
                    }
                    
                    self.logger.info(
                        f" Coordinate: ({result.x:.2f}, {result.y:.2f}, {result.z:.2f})m, "
                        f"dist={result.distance:.2f}m, theta={result.theta:.2f}rad"
                    )
                    
                    return {
                        'success': True,
                        'message': result.message,
                        'x': result.x,
                        'y': result.y,
                        'z': result.z,
                        'distance': result.distance,
                        'theta': result.theta,
                        'target_name': result.target_name,
                        'frame': result.frame
                    }
                else:
                    self.logger.warn(f"️ {result.message}")
                    return {
                        'success': False,
                        'message': result.message,
                        'x': 0.0,
                        'y': 0.0,
                        'z': 0.0,
                        'distance': 0.0,
                        'theta': 0.0,
                        'target_name': result.target_name,
                        'frame': ''
                    }
            else:
                self.logger.error(" Risposta vuota da get_tracked_subject_coordinates")
                return {
                    'success': False,
                    'message': 'Empty response',
                    'x': 0.0,
                    'y': 0.0,
                    'z': 0.0,
                    'distance': 0.0,
                    'theta': 0.0,
                    'target_name': '',
                    'frame': ''
                }
        
        self.logger.error(" Timeout get_tracked_subject_coordinates service")
        return None




    def get_tracked_subject_data(self):
        """
        Ritorna ultima cache coordinate tracking.
        
        Returns:
            dict: {
                'x': float,
                'y': float,
                'z': float,
                'theta': float,
                'target': str,
                'distance': float
            }
        
        Note:
            Preferibile chiamare call_get_tracked_subject_coordinates() per dati aggiornati.
        """
        return {
            'x': self.latest_tracked_subject_data.get('x', 0.0),
            'y': self.latest_tracked_subject_data.get('y', 0.0),
            'z': self.latest_tracked_subject_data.get('z', 0.0),
            'theta': self.latest_tracked_subject_data.get('theta', 0.0),
            'target': self.latest_tracked_subject_data.get('target', ''),
            'distance': self.latest_tracked_subject_data.get('distance', 0.0)
        }




    def call_get_image(self, camera_index: int = 0, resolution: int = 2, file_name: str = None):
        """
        Chiama service GetImage passando file_name, poi legge immagine da disco e la converte in base64
        
        Returns:
            dict con:
                - success: bool
                - message: str
                - image_data: str (base64) se success=True
                - format: str ('jpeg')
                - resolution: str (es. '640x480')
                - camera: str ('superiore'/'inferiore')
        """
        if file_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            file_name = f"pepper_photo_{timestamp}_cam{camera_index}.jpg"

        req = GetImage.Request()
        req.camera_index = camera_index
        req.resolution = resolution
        req.file_name = file_name

        future = self.get_image_client.call_async(req)
        rclpy.spin_until_future_complete(self.node, future)

        if not future.done():
            return {
                "success": False,
                "message": "Timeout chiamata servizio get_image"
            }

        response = future.result()

        if response is None:
            return {
                "success": False,
                "message": "Nessuna risposta dal servizio get_image"
            }

        if not response.success:
            return {
                "success": False,
                "message": f"Errore acquisizione: {response.message}"
            }

        # Ora leggere file salvato su disco e convertire in base64
        base_path = os.environ.get("ROS2_CAPTURES_PATH",
                    "/home/daniele/Scrivania/ros2_ws/src/qi_unipa_2/pepper_captures")
        filepath = os.path.join(base_path, file_name)

        if not os.path.exists(filepath):
            return {
                "success": False,
                "message": f"File immagine non trovato: {filepath}"
            }

        try:
            # Leggi immagine con OpenCV per calcolare dimensioni
            cv_image = cv2.imread(filepath)
            if cv_image is None:
                return {
                    "success": False,
                    "message": "Errore lettura file immagine da disco"
                }

            with open(filepath, "rb") as f:
                image_base64 = base64.b64encode(f.read()).decode('utf-8')

            return {
                "success": True,
                "message": f"Foto caricata da file: {file_name}",
                "image_data": image_base64,
                "format": "jpeg",
                "resolution": f"{cv_image.shape[1]}x{cv_image.shape[0]}",
                "camera": "superiore" if camera_index == 0 else "inferiore"
            }

        except Exception as e:
            return {
                "success": False,
                "message": f"Errore conversione immagine: {str(e)}"
            }





    def call_play_animation(self, animation_type: str, repetitions: int = 1, side: str = "right", direction: str = "front", duration: float = 3.0):
        """Chiama service PlayAnimation per eseguire animazioni predefinite"""
        req = PlayAnimation.Request()
        req.animation_type = animation_type
        req.repetitions = repetitions
        req.side = side
        req.direction = direction
        req.duration = duration
        future = self.play_animation_client.call_async(req)
        rclpy.spin_until_future_complete(self.node, future)
        if future.done():
            return future.result()
        return None


    # Purtroppo non funziona bene, attualmente in disuso
    def _get_3d_coordinates(self, pixel_x: int, pixel_y: int) -> dict:   
        
        # Prepara request
        request = GetCameraCoordinates.Request()
        request.pixel_x = pixel_x
        request.pixel_y = pixel_y
        request.camera_index = 0
        
        # Chiama service
        future = self.get_camera_coordinates_client.call_async(request)
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=5.0)
        
        # Riceve response
        response = future.result()
        
        # Converte response ROS2 → dict Python (per comodità)
        if response.success:
            return {
                "success": True,
                "x": response.x,
                "y": response.y,
                "z": response.z,
                "distance": response.distance,
                "confidence": response.confidence,
                "message": "OK"
            }
        else:
            return {
                "success": False,
                "message": response.message
            }



    # ========================================
    # === TOPIC HANDLERS (SUBSCRIBERS) ===
    # ========================================


    def sonar_handler(self, msg):
        """Callback che aggiorna i dati sonar"""
        self.latest_sonar['front_sonar'] = msg.front_sonar
        self.latest_sonar['back_sonar'] = msg.back_sonar

        #  CHIAMA LA FUNZIONE CENTRALIZZATA
        self.publish_robot_state()

        #  DEBUG COMMENTATO
        # self.logger.info(f"Sonar data received: front={msg.front_sonar}, back={msg.back_sonar}")

    def get_sonar_data(self):
        """Metodo pubblico per ottenere i dati sonar"""
        return {
            'front_sonar': self.latest_sonar['front_sonar'],
            'back_sonar': self.latest_sonar['back_sonar']
        }

    def bumper_handler(self, msg):
        """Callback che aggiorna i dati bumper"""
        self.latest_bumper['left_bumper'] = bool(msg.left)
        self.latest_bumper['right_bumper'] = bool(msg.right)
        self.latest_bumper['back_bumper'] = bool(msg.back)

        #  CHIAMA LA FUNZIONE CENTRALIZZATA
        self.publish_robot_state()

        #  DEBUG COMMENTATO
        # self.logger.info(f"Bumper data received: left={msg.left}, right={msg.right}, back={msg.back}")


    def get_bumper_data(self):
        """Metodo pubblico per ottenere i dati bumper"""
        return {
            'left_bumper': self.latest_bumper['left_bumper'],
            'right_bumper': self.latest_bumper['right_bumper'],
            'back_bumper': self.latest_bumper['back_bumper']
        }


    def battery_handler(self, msg):
        """Callback che aggiorna i dati batteria"""
        import re
        try:
            # Estrai il valore numerico dalla stringa
            charge_str = msg.charge_percent
            current_str = msg.current_ampere
            temp_str = msg.temperature

            # Parse con regex
            charge_match = re.search(r'([0-9.]+)', charge_str)
            current_match = re.search(r'([0-9.]+)', current_str)
            temp_match = re.search(r'([0-9.]+)', temp_str)

            self.latest_battery['charge_percent'] = float(charge_match.group(1)) if charge_match else 100.0
            self.latest_battery['current_ampere'] = float(current_match.group(1)) if current_match else 0.0
            self.latest_battery['temperature'] = float(temp_match.group(1)) if temp_match else 30.0
            self.latest_battery['charging'] = msg.charging

            #  CHIAMA LA FUNZIONE CENTRALIZZATA
            self.publish_robot_state()

            #  LOG PERIODICO (COMMENTATO PER DEBUG)
            # now = datetime.now()
            # if (now - self.last_battery_log) >= self.log_interval:
            #     self.logger.info(
            #         f" Battery data: {self.latest_battery['charge_percent']:.1f}%, "
            #         f"{self.latest_battery['current_ampere']:.2f}A, "
            #         f"{self.latest_battery['temperature']:.1f}°C, "
            #         f"charging={self.latest_battery['charging']}"
            #     )
            #     self.last_battery_log = now

        except Exception as e:
            self.logger.error(f"Errore nel parsing battery data: {e}")
            self.latest_battery['charge_percent'] = 85.0
            self.latest_battery['current_ampere'] = 0.5
            self.latest_battery['temperature'] = 30.0
            self.latest_battery['charging'] = False

    def get_battery_data(self):
        """Metodo pubblico per ottenere i dati batteria"""
        return {
            'charge_percent': self.latest_battery['charge_percent'],
            'current_ampere': self.latest_battery['current_ampere'],
            'temperature': self.latest_battery['temperature'],
            'charging': self.latest_battery['charging']
        }



    def hand_touch_handler(self, msg):
        """Callback che aggiorna i sensori di tatto sulle mani"""
        self.latest_hand_touch['left_hand'] = float(msg.left_hand)
        self.latest_hand_touch['right_hand'] = float(msg.right_hand)

        #  CHIAMA LA FUNZIONE CENTRALIZZATA
        self.publish_robot_state()

        #  DEBUG COMMENTATO
        # self.logger.info(f"Hand touch: left={msg.left_hand}, right={msg.right_hand}")

    def get_hand_touch_data(self):
        return {
            'left_hand': self.latest_hand_touch['left_hand'],
            'right_hand': self.latest_hand_touch['right_hand']
        }

    def head_touch_handler(self, msg):
        """Callback che aggiorna i sensori di tatto sulla testa"""
        self.latest_head_touch['front'] = float(msg.front)
        self.latest_head_touch['middle'] = float(msg.middle)
        self.latest_head_touch['rear'] = float(msg.rear)

        #  CHIAMA LA FUNZIONE CENTRALIZZATA
        self.publish_robot_state()

        #  DEBUG COMMENTATO
        # self.logger.info(f"Head touch: front={msg.front}, middle={msg.middle}, rear={msg.rear}")

    def get_head_touch_data(self):
        return {
            'front': self.latest_head_touch['front'],
            'middle': self.latest_head_touch['middle'],
            'rear': self.latest_head_touch['rear']
        }



    def imu_handler(self, msg):
        """Callback IMU (accelerometro + giroscopio)"""
        self.latest_imu['accel_x'] = msg.accel_x
        self.latest_imu['accel_y'] = msg.accel_y
        self.latest_imu['accel_z'] = msg.accel_z
        self.latest_imu['gyro_x'] = msg.gyro_x
        self.latest_imu['gyro_y'] = msg.gyro_y
        self.latest_imu['gyro_z'] = msg.gyro_z
        self.latest_imu['angle_x'] = msg.angle_x
        self.latest_imu['angle_y'] = msg.angle_y

        #  CHIAMA LA FUNZIONE CENTRALIZZATA
        self.publish_robot_state()

        #  LOG PERIODICO (COMMENTATO PER DEBUG)
        # now = datetime.now()
        # if (now - self.last_imu_log) >= self.log_interval:
        #     self.logger.info(
        #         f" IMU - Accel: ({self.latest_imu['accel_x']:.2f}, {self.latest_imu['accel_y']:.2f}, {self.latest_imu['accel_z']:.2f}), "
        #         f"Gyro: ({self.latest_imu['gyro_x']:.2f}, {self.latest_imu['gyro_y']:.2f}, {self.latest_imu['gyro_z']:.2f})"
        #     )
        #     self.last_imu_log = now

    def get_imu_data(self):
        return {
            'accel_x': self.latest_imu['accel_x'],
            'accel_y': self.latest_imu['accel_y'],
            'accel_z': self.latest_imu['accel_z'],
            'gyro_x': self.latest_imu['gyro_x'],
            'gyro_y': self.latest_imu['gyro_y'],
            'gyro_z': self.latest_imu['gyro_z'],
            'angle_x': self.latest_imu['angle_x'],
            'angle_y': self.latest_imu['angle_y']
        }





    '''
    def stt_handler(self, msg):
        """Callback che aggiorna l'ultima trascrizione ricevuta"""
        import time
        self.latest_transcription['text'] = msg.data
        self.latest_transcription['timestamp'] = time.time()
        self.logger.info(f"[QU2_CONTROLLER]Trascrizione STT ricevuta: {msg.data}")
    


    def get_transcription(self):
        """Metodo pubblico per ottenere l'ultima trascrizione"""
        if self.latest_transcription['text'] is None:
            return None
        return {
            'text': self.latest_transcription['text'],
            'timestamp': self.latest_transcription['timestamp']
        }
    '''



    def video_handler(self, msg: Image):
        """Callback che aggiorna il frame video corrente"""
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.latest_video_frame = cv_image
            #  DEBUG COMMENTATO
            # self.logger.info('[QU2_CONTROLLER]Ricevuto frame video')
        except Exception as e:
            self.logger.error(f"Errore nella conversione immagine: {e}")



    def get_latest_video_frame(self):
        """Metodo pubblico per ottenere l'ultimo frame video"""
        return self.latest_video_frame


        

    def tracking_state_handler(self, msg):
        """
        Callback per topic /pepper/topics/tracking_state.
        Aggiorna stato tracking interno.
        
        Args:
            msg (TrackingState): Messaggio con campo is_tracking_on
        """
        self.tracking_state = msg.is_tracking_on
        
        if msg.is_tracking_on:
            self.logger.debug("[QU2_CONTROLLER]  Tracking: ON")
        else:
            self.logger.debug("[QU2_CONTROLLER]  Tracking: OFF")


    def get_tracking_state(self):
        """
        Verifica se tracking è attualmente attivo.
        
        Returns:
            bool: True se tracking attivo, False altrimenti
        """
        return self.tracking_state

    # ========================================
    # FUNZIONE PER TOOL: ESECUZIONE TEST
    # ========================================
    
    def execute_tests(self, tests: list) -> dict:
        """
        Funzione chiamata dal tool LLM per eseguire test
        BLOCCA fino a completamento di tutti i test
        
        Args:
            tests: ["minicog"], ["must"], ["mobilita"] o combinazioni
        
        Returns:
            {"success": bool, "results": list}
        """
        self.logger.info(f"[TOOL] execute_tests: {tests}")
        
        results = []
        
        for test_name in tests:
            try:
                if test_name == "minicog":
                    result = self.user_test.execute_minicog()
                
                elif test_name == "must":
                    result = self.user_test.execute_must()
                
                elif test_name == "mobilita":
                    result = self.user_test.execute_mobilita()
                
                else:
                    result = {"error": f"Test sconosciuto: {test_name}"}
                
                results.append(result)
            
            except Exception as e:
                self.logger.error(f" Errore esecuzione {test_name}: {e}")
                results.append({"error": str(e), "test": test_name})
        
        return {
            "success": True,
            "results": results
        }
    

