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
import time
from rclpy.executors import SingleThreadedExecutor



class TestNode(Node):
    def __init__(self):
        super().__init__('test_node')
        self.node=self
        self.logger= self.node.get_logger()

        # Action client per Walking
        self.walking_client = ActionClient(
            self.node, 
            Walking, 
            '/pepper/actions/walking'
        )
        
        
        self.logger.info("TestNode inizializzato - Action client pronto")




        # INVIA UNA VOLTA AUTOMATICAMENTE
        self.test_walking_once()





    def test_walking_once(self):
        """Esegue UNA VOLTA il test walking"""
        self.logger.info("Eseguo test walking...")
        time.sleep(1.0)  # Aspetta server
        self.send_walking_action(x=1.6, y=0.0, theta=0.0)
        




    def send_walking_action(self, x, y, theta, feedback_callback=None):
        """
        Invia l'action Walking SENZA feedback callback - linea retta pulita
        """
        if not self.walking_client.wait_for_server(timeout_sec=5.0):
            self.logger.warn("Action server /pepper/actions/walking non disponibile")
            return None
        
        goal_msg = Walking.Goal()
        goal_msg.x = x
        goal_msg.y = y
        goal_msg.theta = theta
        
        self.logger.info(
            f"[QU2_CONTROLLER] Invio Walking ({x:.2f}, {y:.2f}, theta={theta:.3f}rad)"
        )
        
        send_goal_future = self.walking_client.send_goal_async(goal_msg)

        self.logger.info(
            f"[QU2_CONTROLLER] Walking inviato"
        )

        rclpy.spin_until_future_complete(self.node, send_goal_future)
        goal_handle = send_goal_future.result()
        
        self.logger.info(
            f"[QU2_CONTROLLER] Walking inviato parte 2"
        )
        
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



def main(args=None):
    rclpy.init(args=args)
    node = TestNode()
    
    try:
        #  SPIN FINO A FINE TEST (5s dopo walking)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()



if __name__ == '__main__':
    main()

