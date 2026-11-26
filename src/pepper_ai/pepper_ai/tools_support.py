import os
from typing import Dict, Any, Optional
import re
from langchain_neo4j import Neo4jGraph
from .qi_unipa_2_controller import RobotController
import time
import base64
import os
import json
import rclpy
from qi_unipa_2_interfaces.srv import GetImage, GetPosition, SetJointAngles
from datetime import datetime
import threading
import time
from std_msgs.msg import String
from rclpy.action import ActionClient
from pepper_ai_interfaces.action import ExecuteTest, RegisterUser
from pepper_ai.llm_manager import LLMManager



class Tools_Support:
    def __init__(self, node=None, memory=None):
        """
        Inizializza Tools_Support.
        
        Args:
            node: nodo ROS2 agent (per creare client ROS2)
            memory: Oggetto memoria condiviso con l'agent principale (opzionale)
        """
        
        self.node = node
        self.memory = memory
        self.graph = None
        self.neo4j_available = False
        self.image_client = None
        self.position_client = None
        self.vlm_client = None
        self.test_complete_event = None
        self.test_results = None
        self.set_joint_client = None
        self.robot_controller = RobotController(node)
        self.llm_manager = LLMManager()

        
        # Imposta le variabili di ambiente per Neo4j
        os.environ["NEO4J_URI"] = "bolt://127.0.0.1:7687"
        os.environ["NEO4J_USERNAME"] = "neo4j"
        os.environ["NEO4J_PASSWORD"] = "12345678"
        
        # Tenta di connettersi a Neo4j
        try:
            self.graph = Neo4jGraph()
            self.neo4j_available = True
            print(" tools_support: Neo4j connesso con successo", flush=True)
        except Exception as e:
            print(f" tools_support: Warning: Neo4j non disponibile: {e}", flush=True)
            self.neo4j_available = False
            self.graph = None
        
        
        self.test_action_client = ActionClient(self.node,ExecuteTest,'/pepper/actions/execute_test')
        
        print("[TOOL_SUPPORT]  Inizializzato con Action Client")
        
        self.register_user_client = ActionClient(self.node, RegisterUser, '/pepper/actions/register_user')

        print("[TOOL_SUPPORT]  Inizializzato Register User Client")



    # Funzione che l'agent utilizza per interpretare i comandi di movimento partendo dal linguaggio naturale 
    # e richiamando l'LLm secondario per la corretta interpretazione (ATTENZIONE GESTISCE ANCHE MOVIMENTO MANI)
    def llm_joint_movement_interpreter(self, user_command: str) -> dict:
        """
        Interpreta comando movimento naturale usando LLM specializzato
        
        Args:
            user_command: Comando in linguaggio naturale (es: "alza braccio destro")
        
        Returns:
            dict: {"names": [...], "angles": [...], "speed": float} (successo)
                OPPURE {"error": "not_interpretable", "reason": str, "suggestion": str} (fallback)
            Angoli in RADIANTI
        
        Raises:
            ValueError: Se formato risposta LLM non valido o parametri fuori range
        """
        
        # Range validi per ogni joint (in radianti)
        ANGLE_LIMITS = {
            "HeadYaw": (-2.0857, 2.0857),
            "HeadPitch": (-0.7068, 0.4451),
            "LShoulderPitch": (-2.0857, 2.0857),
            "RShoulderPitch": (-2.0857, 2.0857),
            "LShoulderRoll": (0.0087, 1.5620),
            "RShoulderRoll": (-1.5620, -0.0087),
            "LElbowYaw": (-2.0857, 2.0857),
            "RElbowYaw": (-2.0857, 2.0857),
            "LElbowRoll": (-1.5620, -0.0087),
            "RElbowRoll": (0.0087, 1.5620),
            "LWristYaw": (-1.8238, 1.8238),
            "RWristYaw": (-1.8238, 1.8238),
            "HipRoll": (-0.5149, 0.5149),
            "HipPitch": (-1.0385, 1.0385),
            "KneePitch": (-0.5149, 0.5149),
            "LHand": (0, 1),  # Binario
            "RHand": (0, 1),  # Binario
        }
        
        try:
            
            llm_manager = self.llm_manager #Riferito all'istanza globale di tools_support
            
            # Chiama LLM specializzato
            response_text = llm_manager.invoke_joint_interpreter_llm(
                user_input=user_command,
                with_examples=False
            )
            
            # ========================================
            # VALIDAZIONE TIPO RISPOSTA
            # ========================================
            if not isinstance(response_text, str):
                raise ValueError(
                    f"Risposta LLM non è stringa: tipo={type(response_text)}"
                )
            
            response_text = response_text.strip()
            
            if not response_text:
                raise ValueError("Risposta LLM vuota")
            
            # Log per debug
            self.node.get_logger().info(
                f"[LLM_JOINT_INTERPRETER] Risposta raw (primi 100 char): '{response_text[:100]}'"
            )
            
            # ========================================
            # TENTATIVO 1: Parse JSON (fallback + movimento)
            # ========================================
            cleaned = response_text.strip()

            # Rimuovi markdown code blocks
            if "```json" in cleaned:
                temp = cleaned.split("```json")
                temp2 = temp[1]
                temp3 = temp2.split("```")
                cleaned = temp3[0]
            elif "```" in cleaned:
                temp = cleaned.split("```")
                temp2 = temp[1]
                temp3 = temp2.split("```")
                cleaned = temp3[0]

            cleaned = cleaned.strip()

            # Cerca JSON nel testo
            start = cleaned.find('{')
            end = cleaned.rfind('}')
            
            if start != -1 and end != -1:
                json_str = cleaned[start:end+1]
                try:
                    result = json.loads(json_str)
                    
                    # CASO 1: Fallback (comando non interpretabile)
                    if "error" in result and result["error"] == "not_interpretable":
                        return {
                            "error": "not_interpretable",
                            "reason": result.get("reason", "Comando non riconosciuto"),
                            "suggestion": result.get("suggestion", "Prova a riformulare il comando")
                        }
                    
                    # CASO 2: Movimento valido (JSON con names/angles)
                    if "names" in result and "angles" in result:
                        names = result["names"]
                        angles = result["angles"]
                        speed = result.get("speed", 0.15)
                        
                        # Validazione base
                        if len(names) != len(angles):
                            raise ValueError(
                                f"Mismatch: {len(names)} joint ma {len(angles)} angoli"
                            )
                        
                        if not (0.01 <= speed <= 0.3):
                            self.node.get_logger().warning(
                                f"[LLM_JOINT_INTERPRETER] Speed {speed} fuori range, uso 0.15"
                            )
                            speed = 0.15
                        
                        # Validazione range per ogni joint
                        for name, angle in zip(names, angles):
                            if name not in ANGLE_LIMITS:
                                raise ValueError(f"Joint '{name}' non riconosciuto")
                            
                            min_angle, max_angle = ANGLE_LIMITS[name]
                            if not (min_angle <= angle <= max_angle):
                                raise ValueError(
                                    f"Angolo per '{name}' fuori range: {angle:.4f} rad "
                                    f"(valido: {min_angle:.4f} a {max_angle:.4f})"
                                )
                        
                        self.node.get_logger().info(
                            f"[LLM_JOINT_INTERPRETER] JSON parse OK → {len(names)} joints"
                        )
                        
                        return {
                            "names": names,
                            "angles": angles,
                            "speed": speed
                        }
                
                except json.JSONDecodeError as e:
                    # Non è JSON valido, prova CSV sotto
                    self.node.get_logger().info(
                        f"[LLM_JOINT_INTERPRETER] JSON parse fallito: {e}, provo CSV"
                    )
                    pass
            
            # ========================================
            # TENTATIVO 2: Parse CSV (formato legacy)
            # ========================================
            cleaned = response_text.strip().replace('\n', '').replace('\r', '')
            
            # Rimuovi eventuali markdown rimasti
            if "```" in cleaned:
                cleaned = cleaned.replace("``````", "").strip()
            
            # Split per punto e virgola (formato: names;angles;speed)
            parts = cleaned.split(';')
            
            if len(parts) != 3:
                raise ValueError(
                    f"Formato CSV non valido. "
                    f"Atteso 3 parti (names;angles;speed), ricevuto {len(parts)}: '{cleaned[:100]}'"
                )
            
            # Parse parametri CSV
            names_str, angles_str, speed_str = parts
            
            # Parse names (separati da virgola)
            names = [n.strip() for n in names_str.split(',') if n.strip()]
            
            # Parse angles (separati da virgola)
            angles = [float(a.strip()) for a in angles_str.split(',') if a.strip()]
            
            # Parse speed
            speed = float(speed_str.strip())
            
            # Validazione base
            if len(names) != len(angles):
                raise ValueError(
                    f"Mismatch: {len(names)} joint ma {len(angles)} angoli"
                )
            
            if not names:
                raise ValueError("Nessun joint specificato")
            
            if not (0.01 <= speed <= 0.3):
                self.node.get_logger().warning(
                    f"[LLM_JOINT_INTERPRETER] Speed {speed} fuori range, uso 0.15"
                )
                speed = 0.15
            
            # Validazione range per ogni joint
            for name, angle in zip(names, angles):
                if name not in ANGLE_LIMITS:
                    raise ValueError(f"Joint '{name}' non riconosciuto")
                
                min_angle, max_angle = ANGLE_LIMITS[name]
                if not (min_angle <= angle <= max_angle):
                    raise ValueError(
                        f"Angolo per '{name}' fuori range: {angle:.4f} rad "
                        f"(valido: {min_angle:.4f} a {max_angle:.4f})"
                    )
            
            self.node.get_logger().info(
                f"[LLM_JOINT_INTERPRETER] CSV parse OK → {len(names)} joints"
            )
            
            return {
                "names": names,
                "angles": angles,
                "speed": speed
            }
        
        except ValueError as e:
            # Errore interpretazione → propaga per gestione fallback nel tool
            raise ValueError(f"Errore interpretazione comando '{user_command}': {str(e)}")
        
        except Exception as e:
            # Errore generico critico
            import traceback
            self.node.get_logger().error(
                f"[LLM_JOINT_INTERPRETER] Errore critico: {e}\n{traceback.format_exc()}"
            )
            raise ValueError(f"Errore sistema: {str(e)}")







    def analyze_environment(self, node, image_client, position_client, set_joint_client, mock_mode=False, use_vlm_on_mock=True, use_depth=False):
        """
        Cattura un'immagine e la analizza con VLM.
        VLM restituisce analisi + lista oggetti => lista oggetti vieni usata per proporre attività

        Args:
            use_vlm_on_mock: bool - In mock_mode, usa VLM reale su foto test
            use_depth: bool - Integra depth camera (default: False - depth non funzionante)
        """
        self.agent_node=node
        logger=self.agent_node.get_logger()
        # ======================================================================
        # MODALITA 1:  mock_mode=True e use_vlm_on_mock=True (flusso A->B->C)
        # ======================================================================
        if mock_mode and use_vlm_on_mock: 
            logger.warning(" [ANALYZE_ENVIRONMENT] Avviso: si sta utilizando realmente il VLM in modalità mock!")
            logger.warning(" Ricorda di disattivare use_vlm_on_mock una volta finito il debug!")
            
            # Usa codice REALE ma con foto mock fissa
            mock_image_path = os.path.join(
                os.environ.get("ROS2_CAPTURES_PATH", "/home/daniele/Scrivania/ros2_ws/src/qi_unipa_2/pepper_captures"),
                "mock_environment_analysis.jpg"  # ← FOTO TEST
            )
            
            # Salta cattura foto → usa foto mock esistente
            robot_x, robot_y, robot_theta = 0.0, 0.0, 0.0  # Posizione fissa per test

            #FLUSSO 1: STEP A, B e C
            # === STEP A: CODIFICA IMMAGINE MOCK ===
            logger.info(" Step A - Codifica IMMAGINE MOCK per VLM...")
            with open(mock_image_path, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode('utf-8')
            logger.info(f" Immagine mock codificata: {mock_image_path}")
            
            # === STEP B: ANALISI VLM REALE CON MODALITA' MOCK ===
            logger.info(" Step B - VLM REALE su foto mock...")
            llm_manager = self.llm_manager 
            response_text = llm_manager.invoke_vision_vlm(
                image_b64=img_b64,
                robot_x=robot_x,
                robot_y=robot_y,
                robot_theta=robot_theta,
                with_examples=False,
                request_bounding_boxes=True
            )
            
            # Parse JSON (IDENTICO al reale)
            text = response_text.strip()
            start = text.find('{')
            end = text.rfind('}')
            if start != -1 and end != -1:
                text = text[start:end+1]
            result = json.loads(text)
            logger.info(" VLM reale su mock completato")
            # === STEP C: QUERY NEO4J [SAFE] ===
            logger.info(" Step C - Estrazione oggetti + Query Neo4j suggerimenti...")
            try:
                # C.1: Estrai RAW
                raw_objects = result.get("objects", [])
                
                # C.2: Normalizza SICURO (gestisce stringhe/liste)
                normalized_names_raw = self.normalize_object_list(result, logger)
                
                #  FIX: Trasforma in lista nomi Title Case
                if isinstance(normalized_names_raw, list):
                    if normalized_names_raw and isinstance(normalized_names_raw[0], str):
                        # È lista stringhe → OK
                        normalized_names = normalized_names_raw
                    else:
                        # È lista dict → estrai nomi
                        normalized_names = [obj.get("name", "") for obj in normalized_names_raw]
                else:
                    normalized_names = []
                
                logger.info(f" Normalizzati: {normalized_names}")
                
                # C.3: Query Neo4j
                grouped_suggestions = self.get_suggested_actions(normalized_names, self.agent_node)
                
                # C.4: Mappa azioni
                suggestions_by_object = {}
                if isinstance(grouped_suggestions, list):
                    for entry in grouped_suggestions:
                        if isinstance(entry, dict) and "object" in entry:
                            obj_name = entry["object"].lower()
                            suggestions_by_object[obj_name] = entry.get("actions", [])
                
                # C.5: ATTACCA azioni agli oggetti RAW
                attached_count = 0
                for obj in raw_objects:
                    obj_name = obj.get("name", "").lower()
                    obj["suggested_actions"] = suggestions_by_object.get(obj_name, [])
                    if obj["suggested_actions"]:
                        attached_count += 1
                
                result["object_list"] = normalized_names  # Lista nomi pulita
                result["suggested_actions"] = grouped_suggestions
                
                logger.info(f" STEP C: {len(normalized_names)} normalizzati, {attached_count} con azioni")
                
            except Exception as e:
                logger.warning(f"️ STEP C fallito: {e}")
                for obj in result.get("objects", []):
                    obj["suggested_actions"] = []
                result["suggested_actions"] = []
                result["object_list"] = []



            # === CALCOLA THETA ===
            if "objects" in result:
                for obj in result["objects"]:
                    obj["coordinate_source"] = "vlm_estimated"
                    if "coordinates" in obj and "x" in obj["coordinates"] and "y" in obj["coordinates"]:
                        try:
                            x = obj["coordinates"]["x"]
                            y = obj["coordinates"]["y"]
                            
                            #  THETA INLINE (5 righe!)
                            import math
                            theta = math.atan2(y, x)
                            distance = math.sqrt(x**2 + y**2)
                            theta_degrees = math.degrees(theta)
                            
                            obj["theta"] = theta
                            obj["theta_degrees"] = theta_degrees
                            obj["distance"] = distance  # Bonus!
                            
                        except Exception as e:
                            logger.warning(f"️ {obj.get('name', 'unknown')}: theta fallito ({e})")

            logger.info(f" Mock+VLM completato")   # aggiungere questo per vedere tutto il json-> : {result}")
            return result

        # ==========================================================================================================
        # MODALITA 2:  mock_mode=True e use_vlm_on_mock=False (una sola chiamata alla funzione mock analisys)
        # ==========================================================================================================
        if mock_mode:
            logger.info(" MOCK MODE - Uso dati simulati fissi...")
            return self.mock_environment_analysis(node, logger)
        
        #----------------------------------------------------------------------
        # ==============================================================================
        # MODALITA 3: mock_mode=False ossia modalità REALE (Flusso 1->2->3->4->5->6)
        # ==============================================================================


        # ========== VALIDAZIONI ==========
        if image_client is None:
            logger.error(" Image client NON disponibile")
            raise RuntimeError("Image client non disponibile")
        
        if position_client is None:
            logger.error(" Position client NON disponibile")
            raise RuntimeError("Position client non disponibile")

        if set_joint_client is None:
            logger.error(" SetJoint client NON disponibile")
            raise RuntimeError("SetJoint client non disponibile")
        
        if node is None:
            logger.error(" Node ROS2 NON disponibile")
            raise RuntimeError("Node ROS2 non disponibile")
        
        # === STEP 1: CATTURA IMMAGINE E POSIZIONE ===
        logger.info(" Step 1 - Richiesta foto e posizione...")
        node.send_talking_sync("Sto osservando l'ambiente dammi qualche secondo...")

        try:
            # Richiesta immagine
            img_req = GetImage.Request()
            img_req.camera_index = 0
            img_req.resolution = 3
            img_req.file_name = "environment_analysis.jpg"

            # Richiesta posizione
            pos_req = GetPosition.Request()
            
            # Richiesta setJoint
            joint_req = SetJointAngles.Request()

            if not image_client.wait_for_service(timeout_sec=5.0):
                logger.error(" Servizio GetImage NON disponibile")
                raise RuntimeError("Servizio GetImage non disponibile")

            if not position_client.wait_for_service(timeout_sec=5.0):
                logger.error(" Servizio GetPosition NON disponibile")
                raise RuntimeError("Servizio GetPosition non disponibile")
            
            if not set_joint_client.wait_for_service(timeout_sec=5.0):
                logger.error(" Servizio SetJointAngles NON disponibile")
                raise RuntimeError("Servizio SetJointAngles non disponibile")
            
            # Chiamata a setJoint per posizionare la testa
            logger.info(" Posizionamento testa per foto ottimale...")

            # Testa orizzontale per foto ambiente (HeadPitch=0)
            joint_req.names = ["HeadPitch"]
            joint_req.angles = [0.15]  # (range: -0.7068 a 0.4451)
            joint_req.speed = 0.15    # Velocità moderata

            future_joint = set_joint_client.call_async(joint_req)
            rclpy.spin_until_future_complete(node, future_joint)
            response_joint = future_joint.result()

            if response_joint is None or not response_joint.success:
                error_msg0 = response_joint.message if response_joint else 'Servizio non disponibile'
                logger.warning(f"️ Posizionamento testa fallito: {error_msg0} - continuo comunque")
            else:
                logger.info(" Testa posizionata correttamente")
                import time
                time.sleep(0.5)

            # Chiamata a GetImage
            future_img = image_client.call_async(img_req)
            rclpy.spin_until_future_complete(node, future_img)
            response_img = future_img.result()

            if response_img is None or not response_img.success:
                error_msg1 = response_img.message if response_img else 'Unknown error'
                logger.error(f" Errore cattura immagine: {error_msg1}")
                raise RuntimeError(f"Errore nella cattura immagine: {error_msg1}")

            logger.info(" Foto ricevuta")

            # Chiamata a GetPosition
            future_pos = position_client.call_async(pos_req)
            rclpy.spin_until_future_complete(node, future_pos)
            response_pos = future_pos.result()

            if response_pos is None:
                logger.error(" Errore ottenimento posizione")
                raise RuntimeError("Errore nell'ottenimento della posizione")

            # Estrai coordinate
            robot_x = response_pos.x
            robot_y = response_pos.y
            robot_theta = response_pos.theta
            
            logger.info(f" Posizione robot ottenuta: x={robot_x:.2f}, y={robot_y:.2f}, theta={robot_theta:.2f} rad")
        
        except Exception as e:
            logger.error(f" Step 1 fallito: {e}")
            raise
        
        # === STEP 2: VERIFICA FILE IMMAGINE ===
        logger.info(" Step 2 - Verifica file...")
        try:
            base_path = os.environ.get("ROS2_CAPTURES_PATH", 
                                        "/home/daniele/Scrivania/ros2_ws/src/qi_unipa_2/pepper_captures")
            os.makedirs(base_path, exist_ok=True)
            filepath = os.path.join(base_path, "environment_analysis.jpg")
            
            if not os.path.exists(filepath):
                logger.error(f" File NON trovato: {filepath}")
                raise RuntimeError(f"Immagine non trovata: {filepath}")
            
            logger.info(" Step 2 completato - File verificato")
        except Exception as e:
            logger.error(f" Step 2 fallito: {e}")
            raise
        
        # === STEP 3: CODIFICA IMMAGINE ===
        logger.info(" Step 3 - Codifica immagine...")
        try:
            with open(filepath, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode('utf-8')
            logger.info(f" Step 3 completato - Immagine codificata")
        except Exception as e:
            logger.error(f" Step 3 fallito: {e}")
            raise


        # === STEP 4: ANALISI VLM ===
        logger.info(" Step 4 - Analisi VLM...")
        try:
            llm_manager = self.llm_manager 
            
            logger.info(" Step 4.1 - Invio richiesta VLM...")
            response_text = llm_manager.invoke_vision_vlm(
                image_b64=img_b64,
                robot_x=robot_x,
                robot_y=robot_y,
                robot_theta=robot_theta,
                with_examples=False,
                request_bounding_boxes=True
            )
            node.send_talking_sync("Ci sono quasi...")
            logger.info(" Step 4.2 - Parsing risposta VLM...")
            
            # Parse JSON dalla risposta
            text = response_text.strip()
            start = text.find('{')
            end = text.rfind('}')
            if start != -1 and end != -1:
                text = text[start:end+1]

            result = json.loads(text)
            
            logger.info(" Step 4 completato - Analisi finita")
            
        except Exception as e:
            logger.error(f" Step 4 fallito: {e}")
            raise

        # === STEP 5: QUERY NEO4J PER SUGGERIMENTI (NORMALIZZATO + PULITO) ===
        logger.info(" Step 5 - Query Neo4j suggerimenti...")
        try:
            # 5.1: Estrai RAW e NORMALIZZATI
            raw_objects = result.get("objects", [])
            normalized_names = self.normalize_object_list(result, logger)  # ← GIÀ lista di stringhe!
            
            # 5.2: Passa direttamente a Neo4j
            logger.info(f" PASSO A NEO4J: {normalized_names}")
            
            grouped_suggestions = self.get_suggested_actions(normalized_names, self.agent_node)
            logger.info(f"Risultato query: {len(grouped_suggestions)} gruppi suggerimenti")
            
            # 5.3: Mappa oggetto→azioni (solo con azioni)
            suggestions_by_object = {
                entry["object"].lower(): entry["actions"]
                for entry in grouped_suggestions if entry.get("actions")
            }
            
            # 5.4: ATTACCA azioni agli oggetti RAW (non normalized!)
            for obj in raw_objects:
                obj_name = obj["name"].lower()
                obj["suggested_actions"] = suggestions_by_object.get(obj_name, [])
            
            # 5.5: Crea object_list strutturato da nomi normalizzati
            normalized_objects = []
            for norm_name in normalized_names:
                # Trova oggetto originale corrispondente
                matching_raw = next(
                    (o for o in raw_objects if o["name"].split()[0].lower() == norm_name.lower()),
                    None
                )
                if matching_raw:
                    normalized_objects.append({
                        "name": norm_name,
                        "suggested_actions": matching_raw.get("suggested_actions", []),
                        "coordinates": matching_raw.get("coordinates", {}),
                        "theta": matching_raw.get("theta"),
                        "distance": matching_raw.get("distance")
                    })
            
            result["suggested_actions"] = grouped_suggestions
            result["object_list"] = normalized_objects
            
            # Conta oggetti CON azioni
            attached_count = sum(1 for obj in raw_objects if obj.get("suggested_actions"))
            logger.info(
                f" STEP 5: {len(normalized_objects)} obj normalizzati, "
                f"{len(grouped_suggestions)} gruppi, {attached_count} con azioni"
            )
            
        except Exception as e:
            logger.warning(f"️ STEP 5 fallito: {e}")
            # Fallback pulito
            for obj in result.get("objects", []):
                obj["suggested_actions"] = []
            result["suggested_actions"] = []
            result["object_list"] = []


        # === STEP 6: CALCOLA THETA ===
        if "objects" in result:
            for obj in result["objects"]:
                obj["coordinate_source"] = "vlm_estimated"
                if "coordinates" in obj and "x" in obj["coordinates"] and "y" in obj["coordinates"]:
                    try:
                        x = obj["coordinates"]["x"]
                        y = obj["coordinates"]["y"]
                        
                        #  CALCOLO THETA + CORREZIONE DISTANZA INLINE
                        import math
                        theta = math.atan2(y, x)
                        distance_raw = math.sqrt(x**2 + y**2)
                        
                        # Correzione distanza (1.3x + 0.2m offset)
                        distance = (distance_raw * 1.3) + 0.2
                        
                        # Ricalcola x,y corretti (mantieni theta)
                        obj["coordinates"]["x"] = distance * math.cos(theta)
                        obj["coordinates"]["y"] = distance * math.sin(theta)
                        
                        theta_degrees = math.degrees(theta)
                        
                        obj["theta"] = theta
                        obj["theta_degrees"] = theta_degrees
                        obj["distance"] = distance
                        
                        logger.debug(f"Theta ({x:.2f},{y:.2f}) → {theta:.3f}rad ({theta_degrees:.1f}°), dist {distance_raw:.2f}m→{distance:.2f}m")
                        
                    except Exception as e:
                        logger.warning(f"️ {obj.get('name', 'unknown')}: theta fallito ({e})")

        if not use_depth:
            logger.info("⏭️ Step 7 SALTATO - uso solo stime VLM")
            logger.info(
                f" Analisi completata: {len(result.get('objects', []))} oggetti; "
                f"{sum(1 for o in result.get('objects', []) if o.get('suggested_actions'))} con suggerimenti"
            )
            return result

        #  RITORNA SEMPRE IL RISULTATO
        logger.info(f" Analisi completata: {len(result.get('objects', []))} oggetti rilevati")
        return result
        




#Ulteriore funzione di supporto ad analyze environment per eseguire la query sul db in modo 
# da suggerire attività su misura all'utente in base agli oggetti presenti nell'ambiente circostante

# ATTENZIONE: LA FUNZIONE TIENE CONTO DEI VINCOLI SULLO STATO DI SALUTE DELL'UTENTE 
# (ad esempio per via di patologie, mobilità,  stato cognitivito ecc)
# quindi non propone azioni che l'utente non può svolgere 

#NB: self.graph.query() RICHIEDE UN NODO PER ESSERE ESEGUITO


    def get_suggested_actions(self, object_names, agent_node):
        """
        Dato un elenco di nomi di oggetti (già normalizzati),
        restituisce una lista.
        Le azioni sono compatibili con stato di mobilità, cognitivo, nutrizionale,
        patologie e intolleranze dell'anziano.
        """
        logger=agent_node.get_logger()

        logger.info(f" Query Neo4j per oggetti: {object_names}")

        if not object_names or not self.neo4j_available:
            return []
        
        # Dizionario temporaneo: nome_oggetto -> lista di azioni
        grouped_actions = {}  # type: dict[str, list[dict]]

        for obj_name in object_names:
            try:
                query = """
                MATCH (a:Anziano)
                MATCH (a)-[:SVOLGERE]->(:TestMobilità)-[:DETERMINARE]->(sm:StatoMobilità)
                MATCH (a)-[:SVOLGERE]->(:TestCognitivo)-[:DETERMINARE]->(sc:StatoCognitivo)
                MATCH (a)-[:SVOLGERE]->(:TestNutrizionale)-[:DETERMINARE]->(sn:StatoNutrizionale)
                OPTIONAL MATCH (a)-[:AVERE]->(p:Patologia)
                OPTIONAL MATCH (a)-[:AVERE]->(i:Intolleranza)
                
                // ATTIVITÀ (descrizione + id)
                OPTIONAL MATCH (o1:Oggetto {nome: $nome})-[:SUGGERIRE]->(att:Attività)
                WHERE (sm)-[:PERMETTERE]->(att)
                AND (sc)-[:PERMETTERE]->(att)
                AND NOT EXISTS { (p)-[:PROIBIRE]->(att) }
                
                // RICETTE (ingredienti + id)
                OPTIONAL MATCH (o2:Oggetto {nome: $nome})-[:SUGGERIRE]->(ric:Ricetta)
                WHERE (sn)-[:PERMETTERE]->(ric)
                AND NOT EXISTS { (i)-[:PROIBIRE]->(ric) }
                
                // ATTIVITÀ FISICA (descrizione + id)
                OPTIONAL MATCH (o3:Oggetto {nome: $nome})-[:SUGGERIRE]->(attf:AttivitàFisica)
                WHERE (sm)-[:PERMETTERE]->(attf)
                AND NOT EXISTS { (p)-[:PROIBIRE]->(attf) }
                
                WITH 
                    COLLECT(DISTINCT {
                        action_id:   att.id
                    }) AS att_list,
                    COLLECT(DISTINCT {
                        action_id:   ric.id
                    }) AS ric_list,
                    COLLECT(DISTINCT {
                        action_id:   attf.id
                    }) AS attf_list
                
                WITH att_list + ric_list + attf_list AS all_suggestions
                UNWIND all_suggestions AS suggestion
                WITH DISTINCT suggestion
                WHERE suggestion.action_id IS NOT NULL
                LIMIT 10
                
                RETURN 
                    suggestion.action_id   AS azione_consigliata
                """
                # si lascia solo id come return poiché già autodescrittivo 
                # gli altri campi eventualmente sono reinseribili aggiungedo questi al return:
                
                #suggestion.action_name AS action_name,
                #suggestion.action_type AS action_type
                 
                result = self.graph.query(query, params={"nome": obj_name})
                
                actions_for_obj = []
                for row in result:
                    action_id = row["azione_consigliata"]
                    
                    if not action_id:
                        continue

                    # id già "autodescrittivo" nel grafo: 
                    actions_for_obj.append({
                        action_id #"id": action_id
                    })
                    logger.info(
                        f" {obj_name} → {action_id}]"
                    )
                
                if actions_for_obj:
                    if obj_name not in grouped_actions:
                        grouped_actions[obj_name] = []
                    grouped_actions[obj_name].extend(actions_for_obj)
            
            except Exception as e:
                logger.error(f" Errore Neo4j in get_suggested_actions per '{obj_name}': {e}")
        
        # Conversione in lista raggruppata
        suggestions = []
        for obj_name, actions in grouped_actions.items():
            suggestions.append({
                "object": obj_name,
                "actions": actions
            })
    
        return suggestions




    #Funzione di supporto dell'analyze environment per estrarre la lista oggetti:
    def normalize_object_list(self, result: dict, logger) -> list:
        """Normalizza: PRIMA parola, rimuovi underscore, applica .title()."""
        objects = result.get("objects", [])
        normalized = []
        
        for obj in objects:
            raw_name = obj.get("name", "").strip()
            if raw_name and len(raw_name) >= 2:
                #  1: Rimuovi underscore → "sedia_ufficio" → "sedia ufficio"
                clean_name = raw_name.replace('_', ' ')
                
                #  2: Prima parola solamente
                first_word = clean_name.split()[0]
                
                #  3: .title() → "Sedia" (automagic!)
                normalized_name = first_word.title()
                
                logger.info(f" '{raw_name}' → '{normalized_name}'")
                normalized.append(normalized_name)
        
        unique = list(dict.fromkeys(normalized))
        logger.info(f" Normalizzati: {unique}")
        return unique




    def mock_environment_analysis(self, node, logger):
        """
        MOCK MODE - 4 oggetti simulati con formato json IDENTICO al reale!
        """
        import math
        
        logger.info(" MOCK MODE - 4 oggetti simulati")
        
        mock_result = {
            "objects_count": 4,
            "objects": [
                {
                    "number": 1,
                    "name": "Scrivania",
                    "position": "centro-destra",
                    "coordinates": {"x": 2.5, "y": -1.2, "z": 0.75},
                    "pixel_center": {"x": 480, "y": 280},
                    "distance": 2.77,
                    "description": "Scrivania in legno marrone con monitor",
                    "suggested_actions": ["dipingere"],
                    "coordinate_source": "depth_measured",
                    "theta": -0.4475,
                    "theta_degrees": -25.64
                },
                {
                    "number": 2,
                    "name": "Monitor", 
                    "position": "centro-destra",
                    "coordinates": {"x": 2.5, "y": -1.0, "z": 1.1},
                    "pixel_center": {"x": 460, "y": 220},
                    "distance": 2.69,
                    "description": "Monitor nero sulla scrivania",
                    "suggested_actions": ["guardare un film"],
                    "coordinate_source": "depth_measured",
                    "theta": -0.3805,
                    "theta_degrees": -21.80
                },
                {
                    "number": 3,
                    "name": "Sedia",
                    "position": "centro-destra", 
                    "coordinates": {"x": 2.2, "y": -0.8, "z": 0.85},
                    "pixel_center": {"x": 440, "y": 300},
                    "distance": 2.34,
                    "description": "Sedia da ufficio nera",
                    "suggested_actions": ["Stretching del collo"],
                    "coordinate_source": "depth_measured",
                    "theta": -0.3488,
                    "theta_degrees": -19.98
                },
                {
                    "number": 4,
                    "name": "Robot",
                    "position": "centro",
                    "coordinates": {"x": 1.8, "y": 0.0, "z": 0.0},
                    "pixel_center": {"x": 320, "y": 380},
                    "distance": 1.8,
                    "description": "Robot quadrupede grigio",
                    "suggested_actions": [],
                    "coordinate_source": "depth_measured",
                    "theta": 0.0,
                    "theta_degrees": 0.0
                }
            ],
            "object_list": ["Scrivania", "Monitor", "Sedia", "Robot"],
            "suggested_actions": [
                {"object": "Scrivania", "actions": [{"id": "dipingere"}]},
                {"object": "Monitor", "actions": [{"id": "guardare un film"}]},
                {"object": "Sedia", "actions": [{"id": "Stretching del collo"}]}
            ],
            "summary": "Ufficio con scrivania, monitor, sedia e robot - suggested_actions incluse"
        }
        
        logger.info(f" MOCK: 4 oggetti + {len(mock_result['suggested_actions'])} gruppi azioni")
        return mock_result




#=============================== SEZIONE 1: Funzioni per la gestione del Knoledge Graph =================================

    def llm_kg_interpreter(self, user_command: str) -> dict:
        """
        IDENTICO a llm_joint_movement_interpreter ma per KG
        Input naturale → {"type": "get/set", "target": "patologie/peso/etc"}
        """
        
        KG_TARGETS = {
            # GET
            "all": "KG_get_all_information",
            "anagrafica": "KG_get_anagraphic",
            "patologie": "KG_get_pathologies", 
            "intolleranze": "KG_get_intolerances",
            "cognitivo": "KG_get_cognitive_status",
            "test_cognitivi": "KG_get_cognitive_tests",
            "nutrizionale": "KG_get_nutritional_status",
            "test_nutrizionali": "KG_get_nutritional_tests",
            "mobilita": "KG_get_mobility_status",
            "test_mobilita": "KG_get_mobility_tests",
            "attivita": "KG_get_activities",
            "attivita_fisiche": "KG_get_PhysicalActivity",
            "ricette": "KG_get_recipes",

            #FUNZIONE DI TEST
            "attività_consigliate_scrivania":"KG_get_suggested_desk_activity",


            #ALTRI GET (DUMMIES)
            "prescrizioni": "KG_get_prescriptions",
            "terapie": "KG_get_therapies",
            "dottore": "KG_get_doctor",
            "parametri_ematici": "KG_get_ematics_parameters",
            "parametri_vitali": "KG_get_vital_parameters",

            # SET  
            #"anagrafica_set": "KG_set_anziano_anagrafica", #DEPRECATA
            #"patologie_set": "KG_set_anziano_patologie", #DEPRECATA
            #"intolleranze_set": "KG_set_anziano_intolleranze", #DEPRECATA
            # "registrazione": "KG_set_registrazione_utente" # IN GESTIONE DIRETTA DA PARTE DELL'LLM CON REGISTERUSERTOOL
        }
        
        try:
            llm_manager = self.llm_manager
            
            # Chiama LLM specializzato
            response_text = llm_manager.invoke_kg_interpreter_llm(user_input=user_command)
            
            self.node.get_logger().info(f"[LLM_KG] Risposta LLM: {response_text[:200]}")
            
            # Parse risposta
            parsed = self._parse_kg_interpreter_response(response_text, KG_TARGETS)
            
            #  Controlla se c'è errore (non assume esiste sempre)
            if "error" in parsed:
                self.node.get_logger().warning(f"[LLM_KG] Errore parsing: {parsed}")
                return parsed
            
            # Esegui funzione selezionata
            func_name = KG_TARGETS[parsed["target"]]
            func_params = parsed.get("params", {})
            
            self.node.get_logger().info(f"[LLM_KG] Eseguo {func_name}({func_params})")
            
            func = getattr(self, func_name)
            result = func(**func_params)
            
            self.node.get_logger().info(f"[LLM_KG] Risultato: {str(result)[:200]}")
            
            return {
                "success": True,
                "type": parsed["type"],
                "target": parsed["target"],
                "function": func_name,
                "result": result
            }
        
        except Exception as e:
            self.node.get_logger().error(f"[LLM_KG] Errore: {e}")
            import traceback
            self.node.get_logger().error(traceback.format_exc())
            return {"error": "system_error", "reason": str(e)}





    def _parse_kg_interpreter_response(self, response_text: str, kg_targets: dict) -> dict:
        """Parse - estrae type/target/params"""
        
        # Estrai JSON (IDENTICO)
        start = response_text.find('{')
        end = response_text.rfind('}')
        if start == -1 or end == -1:
            return {"error": "not_interpretable", "reason": "No JSON trovato"}
        
        json_str = response_text[start:end+1]
        
        try:
            result = json.loads(json_str)
            
            # Validazione IDENTICA
            if "type" not in result or "target" not in result:
                return {"error": "not_interpretable", "reason": "Mancano 'type' o 'target'"}
            
            kg_type = result["type"]  # "get" o "set"
            target = result["target"].lower()  # "patologie", "peso", etc.
            params = result.get("params", {})
            
            if target not in kg_targets:
                return {
                    "error": "not_interpretable",
                    "reason": f"Target '{target}' non valido",
                    "suggestion": f"Target disponibili: {list(kg_targets.keys())}"
                }
            
            if kg_type not in ["get", "set"]:
                return {"error": "not_interpretable", "reason": "Type deve essere 'get' o 'set'"}
            
            return {"type": kg_type, "target": target, "params": params}
        
        except json.JSONDecodeError:
            return {"error": "not_interpretable", "reason": "JSON non valido"}





    # ============================================
    # METODI GET (Retrieval dati)
    # ============================================



    #Modificato da "KG_get_information" ad => "KG_get_all_information"
    # La funzioen restituisce tutto sull'utente 
    def KG_get_all_information(self) -> dict:
        if not self.neo4j_available:
            return {}
        try:
            query = """
            MATCH (a:Anziano)
            OPTIONAL MATCH (a)-[:SVOLGERE]->(tm:TestMobilità)
            OPTIONAL MATCH (a)-[:SVOLGERE]->(tn:TestNutrizionale)
            OPTIONAL MATCH (a)-[:AVERE]->(sc:StatoCognitivo)
            OPTIONAL MATCH (a)-[:SVOLGERE]->(mc:TestCognitivo)
            OPTIONAL MATCH (tp:TrattamentoPassato)-[:ASSOCIATO_A]->(a)
            OPTIONAL MATCH (a)-[:DEVE_FARE]->(tf:TerapiaFisica)
            OPTIONAL MATCH (a)-[:AVERE]->(pe:ParametriEmatici)
            OPTIONAL MATCH (a)-[:AVERE]->(n:StatoNutrizionale)
            OPTIONAL MATCH (a)-[:AVERE]->(m:StatoMobilità)
            OPTIONAL MATCH (a)-[:AVERE]->(p:Patologia)
            OPTIONAL MATCH (a)-[:AVERE]->(i:Intolleranza)
            OPTIONAL MATCH (a)-[:AVERE]->(pv:ParametriVitali)
            RETURN 
            a.id AS id,
            a.nome AS nome,
            a.cognome AS cognome,
            a.peso AS peso,
            a.altezza AS altezza,
            COLLECT(DISTINCT {data: tm.data, punteggio: tm.punteggio}) AS testMobilita,
            COLLECT(DISTINCT {stato: m.stato}) AS statoMobilita,
            COLLECT(DISTINCT {tipo: tn.tipo, data: tn.data, punteggio: tn.punteggio}) AS testNutrizionale,
            COLLECT(DISTINCT {stato: n.stato}) AS statoNutrizionale,
            COLLECT(DISTINCT {stato: sc.stato}) AS statoCognitivo,
            COLLECT(DISTINCT {data: mc.data, punteggio: mc.punteggio}) AS testCognitivo,
            COLLECT(DISTINCT {id: tp.id, descrizione: tp.descrizione}) AS trattamentoPassato,
            COLLECT(DISTINCT {tipo: tf.tipo}) AS terapiaFisica,
            COLLECT(DISTINCT {Ferro: pe.Ferro, Emoglobina: pe.Emoglobina, Potassio: pe.Potassio, Glicemia: pe.Glicemia, Sodio: pe.Sodio, ColesteroloTotale: pe.ColesteroloTotale, Piastrine: pe.Piastrine, GlobuliBianchi: pe.GlobuliBianchi}) AS parametriEmatici,
            COLLECT(DISTINCT {id: p.id, descrizione: p.descrizione}) AS patologie,
            COLLECT(DISTINCT {id: i.id, descrizione: i.descrizione}) AS intolleranze,
            COLLECT(DISTINCT {PressioneSistolica: pv.PressioneSistolica, PressioneDiastolica: pv.PressioneDiastolica, BattitoCardiaco: pv.BattitoCardiaco, TemperaturaCorporea: pv.TemperaturaCorporea, FrequenzaRespiratoria: pv.FrequenzaRespiratoria}) AS parametriVitali
            """
            data_list = self.graph.query(query, params={})
            return data_list[0] if data_list and len(data_list) > 0 else {}
        except Exception:
            return {}



# ATTENZIONE: PRENDE ATTIVITA' PERMESSE SIMULTANEAMENTE DA STATOMOBILITA' E DA STATOCOGNITIVO
    def KG_get_activities(self) -> list: 
        if not self.neo4j_available:
            return []
        try:
            query = """
            MATCH (a:Anziano)-[:SVOLGERE]->(t_m:TestMobilità)-[:DETERMINARE]->(sm:StatoMobilità)
            MATCH (a)-[:SVOLGERE]->(t_c:TestCognitivo)-[:DETERMINARE]->(sc:StatoCognitivo)
            OPTIONAL MATCH (a)-[:AVERE]->(p:Patologia)
            MATCH (sm)-[:PERMETTERE]->(att:Attività)
            MATCH (sc)-[:PERMETTERE]->(att)
            WHERE NOT EXISTS {(p)-[:PROIBIRE]->(att)}
            RETURN 
                att.id AS attivitaId,
                att.descrizione AS descrizioneAttivita
            ORDER BY rand()
            """
            activities_list = self.graph.query(query, params={})
            return activities_list if activities_list else []
        except Exception:
            return []



    def KG_get_PhysicalActivity(self) -> list:
        if not self.neo4j_available:
            return []
        try:
            query = """
            MATCH (a:Anziano)-[:SVOLGERE]->(t:TestMobilità)-[:DETERMINARE]->(s:StatoMobilità)
            OPTIONAL MATCH (a)-[:AVERE]->(p:Patologia)
            MATCH (s)-[:PERMETTERE]->(att:AttivitàFisica)
            WHERE NOT EXISTS {(p)-[:PROIBIRE]->(att)}
            RETURN 
                att.id AS attivitaId,
                att.descrizione AS descrizioneAttivita
            ORDER BY rand()
            """
            activities_list = self.graph.query(query, params={})
            return activities_list if activities_list else []
        except Exception:
            return []
            
            


    def KG_get_recipes(self) -> list:
        if not self.neo4j_available:
            return []
        try: 
            query = """
            MATCH (a:Anziano)-[:SVOLGERE]->(t_n:TestNutrizionale)-[:DETERMINARE]->(n:StatoNutrizionale)
            MATCH (n)-[:PERMETTERE]->(r:Ricetta)
            WHERE NOT EXISTS {
                MATCH (a)-[:AVERE]->(i:Intolleranza)-[:PROIBIRE]->(r)
            }
            RETURN
                r.id AS ricettaId,
                r.ingredienti AS ingredienti
            ORDER BY rand()
            """
            recipes_list = self.graph.query(query, params={})
            return recipes_list if recipes_list else []
        except Exception:
            return []



    def KG_get_anagraphic(self) -> dict:
        if not self.neo4j_available:
            return {}
        try:
            query = """
            MATCH (a:Anziano)
            RETURN 
            a.id AS id,
            a.nome AS nome,
            a.cognome AS cognome,
            a.peso AS peso,
            a.altezza AS altezza
            """
            data_list = self.graph.query(query, params={})
            return data_list[0] if data_list else {}
        except Exception:
            return {}



    def KG_get_pathologies(self) -> list:
        if not self.neo4j_available:
            return []
        try:
            query = """
            MATCH (a:Anziano)-[:AVERE]->(p:Patologia)
            RETURN 
            p.id AS id,
            p.descrizione AS descrizione
            """
            return self.graph.query(query, params={}) or []
        except Exception:
            return []
        


    def KG_get_intolerances(self) -> list:
        if not self.neo4j_available:
            return []
        try:
            query = """
            MATCH (a:Anziano)-[:AVERE]->(i:Intolleranza)
            RETURN 
            i.id AS id,
            i.descrizione AS descrizione
            """
            return self.graph.query(query, params={}) or []
        except Exception:
            return []



#NB: L'anziano è connesso al nodo di Stato tramite il Test, ad esempio:

# "Anziano" è connesso al NODO "TestCognitivo" che è connesso a "StatoCognitivo"

    def KG_get_cognitive_status(self) -> dict:
        if not self.neo4j_available:
            return {}
        try: 
            query = """
            MATCH (a:Anziano)-[:SVOLGERE]->(tc:TestCognitivo)-[:DETERMINARE]->(sc:StatoCognitivo)
            RETURN 
            sc.stato AS statoCognitivo
            """
            data_list = self.graph.query(query, params={})
            return data_list[0] if data_list else {}
        except Exception:
            return {}



    def KG_get_nutritional_status(self) -> dict:
        if not self.neo4j_available:
            return {}
        try:
            query = """
            MATCH (a:Anziano)-[:SVOLGERE]->(tn:TestNutrizionale)-[:DETERMINARE]->(sn:StatoNutrizionale)
            RETURN 
            sn.rischio AS rischioNutrizionale
            """
            data_list = self.graph.query(query, params={})
            return data_list[0] if data_list else {}
        except Exception:
            return {}



    def KG_get_mobility_status(self) -> dict:
        if not self.neo4j_available:
            return {}
        try:
            query = """
            MATCH (a:Anziano)-[:SVOLGERE]->(tm:TestMobilità)-[:DETERMINARE]->(sm:StatoMobilità)
            RETURN 
            sm.stato AS statoMobilita
            """
            data_list = self.graph.query(query, params={})
            return data_list[0] if data_list else {}
        except Exception:
            return {}




    def KG_get_cognitive_tests(self) -> list:
        if not self.neo4j_available:
            return []
        try:
            query = """
            MATCH (a:Anziano)-[:SVOLGERE]->(tc:TestCognitivo)
            RETURN 
            tc.data AS data,
            tc.punteggio AS punteggio,
            tc.risultato AS risultato
            """
            return self.graph.query(query, params={}) or []
        except Exception:
            return []





    def KG_get_nutritional_tests(self) -> list:
        if not self.neo4j_available:
            return []
        try:
            query = """
            MATCH (a:Anziano)-[:SVOLGERE]->(tn:TestNutrizionale)
            RETURN 
            tn.data AS data,
            tn.punteggio AS punteggio,
            tn.rischio AS rischio
            """
            return self.graph.query(query, params={}) or []
        except Exception:
            return []





    def KG_get_mobility_tests(self) -> list:
        if not self.neo4j_available:
            return []
        try:
            query = """
            MATCH (a:Anziano)-[:SVOLGERE]->(tm:TestMobilità)
            RETURN 
            tm.data AS data,
            tm.punteggio AS punteggio,
            tm.risultato AS risultato
            """
            return self.graph.query(query, params={}) or []
        except Exception:
            return []
        


#ALTRO


    def KG_get_prescriptions(self) -> list:
        if not self.neo4j_available:
            return []
        try:
            query = """
            """
            return self.graph.query(query, params={}) or []
        except Exception:
            return []



    def KG_get_vital_parameters(self) -> list:
        if not self.neo4j_available:
            return []
        try:
            query = """
            MATCH (a:Anziano)-[:AVERE]->(pv:ParametriVitali)
            RETURN 
            pv.PressioneSistolica AS pressioneSistolica,
            pv.PressioneDiastolica AS pressioneDiastolica,
            pv.BattitoCardiaco AS battitoCardiaco,
            pv.TemperaturaCorporea AS temperaturaCorporea,
            pv.FrequenzaRespiratoria AS frequenzaRespiratoria
            """
            return self.graph.query(query, params={}) or []
        except Exception:
            return []


    def KG_get_ematics_parameters(self) -> list:
        if not self.neo4j_available:
            return []
        try:
            query = """
            MATCH (a:Anziano)-[:AVERE]->(pe:ParametriEmatici)
            RETURN 
            pe.Potassio AS potassio,
            pe.Emoglobina AS emoglobina,
            pe.ColesteroloTotale AS colesterolo_totale,
            pe.Piastrine AS piastrine,
            pe.Ferro AS ferro,
            pe.Sodio AS sodio,
            pe.GlobuliBianchi AS globuli_bianchi,
            pe.Glicemia AS glicemia
            """
            return self.graph.query(query, params={}) or []
        except Exception:
            return []


    def KG_get_therapies(self) -> list:
        if not self.neo4j_available:
            return []
        try:
            query = """
            MATCH (a:Anziano)-[:SEGUIRE]->(t:Terapia)
            RETURN 
            t.nome AS nome_della_terapia,
            t.farmaci AS farmaci_da_assumere,
            t.durata_giorni AS durata_della_terapia_in_giorni,
            t.target_ematici AS obiettivi_della_terapia
            """
            return self.graph.query(query, params={}) or []
        except Exception:
            return []


    def KG_get_doctor(self) -> dict:
        if not self.neo4j_available:
            return {}
        try:
            query = """
            MATCH (d:Dottore)-[:ASSISTERE]->(a:Anziano)
            RETURN d.nome AS nome_del_dottore, d.cognome AS cognome_del_dottore
            """
            data_list = self.graph.query(query, params={})
            return data_list[0] if data_list else {}
        except Exception:
            return {}

    



    #METODO SET PER l'LLM

    def KG_set_registrazione_utente(
        self, nome: str, cognome: str, peso: Optional[float] = None,
        altezza: Optional[float] = None, patologie: str = "", intolleranze: str = ""
    ) -> str:
        """
        AGGIORNA SEMPRE il PRIMO Anziano - NO CHECK!
        """
        MAPPA_PATOLOGIE = {"mal di gola": "Mal Di Gola", "dolori muscolari": "Dolori Muscolari"}
        MAPPA_INTOLLERANZE = {"glutine": "Glutine", "lattosio": "Lattosio"}
        
        response_parts = []
        
        try:
            #  STEP 1: PRIMO ANZIANO → SET TUTTO (1 QUERY!)
            query_base = """
            MATCH (a:Anziano)
            LIMIT 1
            SET a.nome = $nome, a.cognome = $cognome,
                a.peso = $peso, a.altezza = $altezza,
                a.data_registrazione = datetime()
            RETURN a.nome, a.cognome
            """
            result = self.graph.query(query_base, params={
                'nome': nome, 'cognome': cognome,
                'peso': float(peso) if peso else 0.0,
                'altezza': float(altezza) / 100.0 if altezza else 0.0
            })
            
            response_parts.append(f" Aggiornato: {nome} {cognome}")
            
            #  STEP 2: INTOLLERANZE
            self.graph.query("""
                MATCH (a:Anziano {nome: $nome, cognome: $cognome})-[r:AVERE]->(i:Intolleranza)
                DELETE r
            """, {'nome': nome, 'cognome': cognome})
            
            for i in (intolleranze or "").split(','):
                nome_norm = i.strip().lower()
                nome_corretto = MAPPA_INTOLLERANZE.get(nome_norm)
                if nome_corretto:
                    self.graph.query("""
                        MATCH (a:Anziano {nome: $nome, cognome: $cognome})
                        MATCH (i:Intolleranza {nome: $int_nome})
                        MERGE (a)-[:AVERE]->(i)
                    """, {'nome': nome, 'cognome': cognome, 'int_nome': nome_corretto})
            
            #  STEP 3: PATOLOGIE
            self.graph.query("""
                MATCH (a:Anziano {nome: $nome, cognome: $cognome})-[r:AVERE]->(p:Patologia)
                DELETE r
            """, {'nome': nome, 'cognome': cognome})
            
            for p in (patologie or "").split(','):
                nome_norm = p.strip().lower()
                nome_corretto = MAPPA_PATOLOGIE.get(nome_norm)
                if nome_corretto:
                    self.graph.query("""
                        MATCH (a:Anziano {nome: $nome, cognome: $cognome})
                        MATCH (p:Patologia {nome: $pat_nome})
                        MERGE (a)-[:AVERE]->(p)
                    """, {'nome': nome, 'cognome': cognome, 'pat_nome': nome_corretto})
            
            return "SUCCESS: Anziano aggiornato completamente"
            
        except Exception as e:
            return f" Errore: {str(e)}"


    # Funzioni: per modificare selettivamente patologie e/o intolleranze (o nome utente) sono deprecate 
    # poichè la registrazione è talmente veloce che non conviene impostare l'architettura 
    # per fare modifiche selettive, basta richiedere la modifica all'llm e lui lascerà invariati gli altri dati 
    # di registrazione eseguendo la nuova registrazioen cambiando solo patologie/intolleranze
    # sono comunque conservate in fondo a questo file
        

    def run_ai_user_registration(self, agent_node, nome, cognome, peso, altezza, patologie, intolleranze):
        """Modalità AI per registrare l'utente → STESSA response della pagina web per feedback di registrazione(dict)"""
        
        #  LOG VIA AGENT NODE
        logger = agent_node.get_logger()
        
        # DEBUG 1: INPUT
        logger.info(f"[REGISTER_USER_AI] INPUT: nome='{nome}' cognome='{cognome}' peso={peso} altezza={altezza}")
        logger.info(f"[REGISTER_USER_AI] patologie='{patologie}' intolleranze='{intolleranze}'")
        
        try:
            # Chiama KG
            logger.info("[REGISTER_USER_AI] → Chiamando KG_set_registrazione_utente...")
            result = self.KG_set_registrazione_utente(
                nome=nome, cognome=cognome, peso=peso, altezza=altezza,
                patologie=patologie or "", intolleranze=intolleranze or ""
            )
            
            # DEBUG 2: RESULT KG
            logger.info(f"[REGISTER_USER_AI] ← KG_result='{result}' (len={len(result)})")
            logger.info(f"[REGISTER_USER_AI]   - startswith('SUCCESS:') = {result.startswith('SUCCESS:')}")
            logger.info(f"[REGISTER_USER_AI]   - 'completat' in lower() = {'completat' in result.lower()}")
            logger.info(f"[REGISTER_USER_AI]   - 'success' in lower() = {'success' in result.lower()}")
            
            # LOGICA SUCCESS
            if "completat" in result.lower() or "success" in result.lower() or result.startswith("SUCCESS:"):
                logger.info("[REGISTER_USER_AI]  MATCH SUCCESS → Ritorno success=True")
                return {
                    "success": True,
                    "nome": nome or "",
                    "cognome": cognome or "",
                    "altezza": str(altezza or ""),
                    "peso": str(peso or ""),
                    "patologie": patologie or "",
                    "intolleranze": intolleranze or "",
                    "timestamp": datetime.now().isoformat()
                }
            else:
                logger.warning("[REGISTER_USER_AI]  NO MATCH → Ritorno success=False")
                logger.warning(f"[REGISTER_USER_AI]  RESULT COMPLETO:\n{result}")
                return {
                    "success": False,
                    "message": result
                }
                
        except Exception as e:
            logger.error(f"[REGISTER_USER_AI] ECCEZIONE: {str(e)}")
            import traceback
            logger.error(f"[REGISTER_USER_AI] TRACEBACK:\n{traceback.format_exc()}")
            return {
                "success": False,
                "message": f"Eccezione: {str(e)}"
            }



    # FUNZIONE DI SUPPORTO CHE CREA IL CLIENT PER L'AZIONE DI EXECUTETEST (IL CUI SERVER È NEL SUPERVISOR) 
    # PER POTER ESSERE MAPPATA COME TOOL ED ESSERE USATA DALL'AGENT 
    def execute_test_action(self, test_type: str, user_id: str = "current_user"):
        self.node.get_logger().info(f"[TOOL] Richiesta esecuzione test: {test_type}")

        if not self.test_action_client.wait_for_server(timeout_sec=10.0):
            return {"success": False, "error": "Supervisor non disponibile"}

        goal = ExecuteTest.Goal()
        goal.test_type = test_type
        goal.user_id = user_id

        send_goal_future = self.test_action_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self.node, send_goal_future, timeout_sec=10)
        if not send_goal_future.done():
            return {"success": False, "error": "Timeout invio goal"}

        goal_handle = send_goal_future.result()
        if not goal_handle.accepted:
            return {"success": False, "error": "Goal rifiutato"}

        self.node.get_logger().info("[TOOL] Goal accettato, attendo completamento...")

        # Aspetta il completamento (bloccante)
        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self.node, result_future, timeout_sec=1800)  # 30 min max
        if not result_future.done():
            return {"success": False, "error": "Timeout esecuzione test"}

        result = result_future.result().result

        self.node.get_logger().info(f"[TOOL] Test completato: {result.success}")

        return {
            "success": result.success,
            "test_type": result.test_type,
            "results": json.loads(result.results_json) if result.results_json else {},
            "timestamp": result.timestamp
        }



    def call_register_user_action(self):
        """ Chiama ACTION register_user con polling non bloccante"""
        from pepper_ai_interfaces.action import RegisterUser
        
        if not self.register_user_client.wait_for_server(timeout_sec=10.0):
            self.node.get_logger().error("[TOOL] Supervisor non disponibile")
            return None
        
        goal = RegisterUser.Goal()
        
        # Invia goal
        send_goal_future = self.register_user_client.send_goal_async(goal)
        
        #  POLLING invio goal
        timeout = time.time() + 10
        while not send_goal_future.done() and time.time() < timeout:
            rclpy.spin_once(self.node, timeout_sec=0.1)
            time.sleep(0.05)
        
        if not send_goal_future.done():
            self.node.get_logger().error("[TOOL] Timeout invio goal registrazione")
            return None
        
        goal_handle = send_goal_future.result()
        if not goal_handle.accepted:
            self.node.get_logger().error("[TOOL] Goal registrazione rifiutato")
            return None
        
        self.node.get_logger().info("[TOOL] Registrazione in corso...")
        
        #  POLLING risultato (max 5 min)
        result_future = goal_handle.get_result_async()
        timeout = time.time() + 300
        
        while not result_future.done() and time.time() < timeout:
            rclpy.spin_once(self.node, timeout_sec=0.1)  # Permette callback!
            time.sleep(0.1)
        
        if not result_future.done():
            self.node.get_logger().error("[TOOL] ⏰ Timeout registrazione (5min)")
            return None
        
        result = result_future.result().result
        self.node.get_logger().info(f"[TOOL]  Registrazione completata: {result.success}")
        
        return result



# Funzioni deprecate


'''
    def KG_set_anziano_patologie(self, patologie: str) -> dict:
        """Aggiorna patologie dell'anziano"""
        # ️ MAPPA INTERNA
        MAPPA_PATOLOGIE = {
            "mal di gola": "Mal Di Gola",
            "dolori muscolari": "Dolori Muscolari"
        }
        
        print(f"[CONTROLLER]  KG_set_anziano_patologie: {patologie}")
        
        if not self.neo4j_available:
            return {"success": False, "message": " Database non disponibile"}
        
        try:
            self.graph.query("""
                MATCH (a:Anziano)-[r:AVERE]->(p:Patologia)
                DELETE r
            """)
            
            patologie_aggiunte = []
            patologie_non_trovate = []
            
            for p in patologie.split(',') if patologie else []:
                nome_norm = p.strip().lower()
                nome_corretto = MAPPA_PATOLOGIE.get(nome_norm, p.strip().title())
                
                check = self.graph.query("""
                    MATCH (p:Patologia {nome: $nome})
                    RETURN p
                """, params={"nome": nome_corretto})
                
                if not check:
                    patologie_non_trovate.append(nome_corretto)
                    print(f"[CONTROLLER] ️ Patologia '{nome_corretto}' NON trovata")
                    continue
                
                self.graph.query("""
                    MATCH (a:Anziano)
                    MATCH (p:Patologia {nome: $nome})
                    MERGE (a)-[:AVERE]->(p)
                """, params={"nome": nome_corretto})
                
                patologie_aggiunte.append(nome_corretto)
                print(f"[CONTROLLER]  Patologia aggiunta: '{nome_corretto}'")
            
            message = f" Patologie aggiornate: {', '.join(patologie_aggiunte) if patologie_aggiunte else 'nessuna'}"
            if patologie_non_trovate:
                message += f"\n️ Non trovate: {', '.join(patologie_non_trovate)}"
            
            return {
                "success": True,
                "message": message,
                "data": {
                    "patologie_aggiunte": patologie_aggiunte,
                    "patologie_non_trovate": patologie_non_trovate,
                    "count": len(patologie_aggiunte)
                }
            }
        
        except Exception as e:
            print(f"[CONTROLLER]  Errore patologie: {e}")
            return {"success": False, "message": f" Errore: {str(e)}"}





    def KG_set_anziano_intolleranze(self, intolleranze: str) -> dict:
        """Aggiorna intolleranze dell'anziano"""
        # ️ MAPPA INTERNA
        MAPPA_INTOLLERANZE = {
            "glutine": "Glutine",
            "lattosio": "Lattosio"
        }
        
        print(f"[CONTROLLER] ️ KG_set_anziano_intolleranze: {intolleranze}")
        
        if not self.neo4j_available:
            return {"success": False, "message": " Database non disponibile"}
        
        try:
            self.graph.query("""
                MATCH (a:Anziano)-[r:AVERE]->(i:Intolleranza)
                DELETE r
            """)
            
            intolleranze_aggiunte = []
            intolleranze_non_trovate = []
            
            for i in intolleranze.split(',') if intolleranze else []:
                nome_norm = i.strip().lower()
                nome_corretto = MAPPA_INTOLLERANZE.get(nome_norm, i.strip().title())
                
                check = self.graph.query("""
                    MATCH (i:Intolleranza {nome: $nome})
                    RETURN i
                """, params={"nome": nome_corretto})
                
                if not check:
                    intolleranze_non_trovate.append(nome_corretto)
                    print(f"[CONTROLLER] ️ Intolleranza '{nome_corretto}' NON trovata")
                    continue
                
                self.graph.query("""
                    MATCH (a:Anziano)
                    MATCH (i:Intolleranza {nome: $nome})
                    MERGE (a)-[:AVERE]->(i)
                """, params={"nome": nome_corretto})
                
                intolleranze_aggiunte.append(nome_corretto)
                print(f"[CONTROLLER]  Intolleranza aggiunta: '{nome_corretto}'")
            
            message = f" Intolleranze aggiornate: {', '.join(intolleranze_aggiunte) if intolleranze_aggiunte else 'nessuna'}"
            if intolleranze_non_trovate:
                message += f"\n️ Non trovate: {', '.join(intolleranze_non_trovate)}"
            
            return {
                "success": True,
                "message": message,
                "data": {
                    "intolleranze_aggiunte": intolleranze_aggiunte,
                    "intolleranze_non_trovate": intolleranze_non_trovate,
                    "count": len(intolleranze_aggiunte)
                }
            }
        
        except Exception as e:
            print(f"[CONTROLLER]  Errore intolleranze: {e}")
            return {"success": False, "message": f" Errore: {str(e)}"}





    def KG_set_anziano_anagrafica(self, nome: str = None, cognome: str = None, peso: float = None, altezza: float = None) -> dict:
        """
        Aggiorna SOLO i campi forniti dell'anziano nel DB (quindi può aggiornare i dati anche in modo parziale)
        
        Args:
            nome: Nome utente (opzionale)
            cognome: Cognome utente (opzionale)
            peso: Peso in kg (opzionale)
            altezza: Altezza in m (opzionale)
        
        Returns:
            {"success": bool, "message": str, "data": dict}
        """
        print(f"[CONTROLLER]  KG_set_anziano_anagrafica: nome={nome}, cognome={cognome}, peso={peso}, altezza={altezza}")
        
        if not self.neo4j_available:
            return {"success": False, "message": " Database non disponibile"}
        
        try:
            #  Costruisci SET dinamicamente SOLO per i parametri forniti
            set_clauses = []
            params = {}
            
            if nome is not None and nome.strip():
                set_clauses.append("a.nome = $nome")
                params["nome"] = nome.strip()
            
            if cognome is not None and cognome.strip():
                set_clauses.append("a.cognome = $cognome")
                params["cognome"] = cognome.strip()
            
            if peso is not None and peso > 0:
                set_clauses.append("a.peso = $peso")
                params["peso"] = float(peso)
            
            if altezza is not None and altezza > 0:
                set_clauses.append("a.altezza = $altezza")
                params["altezza"] = float(altezza)
            
            # Se nulla è fornito, ritorna errore
            if not set_clauses:
                return {"success": False, "message": " Nessun campo da aggiornare fornito"}
            
            #  Costruisci query dinamica
            set_string = ", ".join(set_clauses)
            params["data_aggiornamento"] = datetime.now()
            
            query = f"""
            MATCH (a:Anziano)
            LIMIT 1
            SET {set_string},
                a.data_aggiornamento = $data_aggiornamento
            RETURN a
            """
            
            print(f"[CONTROLLER]  Query: {query}")
            print(f"[CONTROLLER]  Params: {params}")
            
            result = self.graph.query(query, params=params)
            
            if not result:
                print("[CONTROLLER] ️ Nessun anziano trovato")
                return {"success": False, "message": " Nessun anziano trovato nel database"}
            
            anziano = result[0].get("a")
            
            # Costruisci messaggio dinamico
            campi_aggiornati = []
            if nome is not None:
                campi_aggiornati.append(f"Nome: {nome}")
            if cognome is not None:
                campi_aggiornati.append(f"Cognome: {cognome}")
            if peso is not None:
                campi_aggiornati.append(f"Peso: {peso}kg")
            if altezza is not None:
                campi_aggiornati.append(f"Altezza: {altezza}m")
            
            messaggio = " " + ", ".join(campi_aggiornati) + " aggiornati"
            print(f"[CONTROLLER] {messaggio}")
            
            return {
                "success": True,
                "message": messaggio,
                "data": {
                    "nome": anziano.get("nome"),
                    "cognome": anziano.get("cognome"),
                    "peso": anziano.get("peso"),
                    "altezza": anziano.get("altezza"),
                    "data_aggiornamento": str(anziano.get("data_aggiornamento"))
                }
            }
        
        except Exception as e:
            print(f"[CONTROLLER]  Errore anagrafica: {e}")
            return {"success": False, "message": f" Errore: {str(e)}"}
        '''


