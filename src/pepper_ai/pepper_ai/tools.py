from typing import Type, List, Optional
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Dict, Any, Optional, Literal
from langchain_core.tools import BaseTool
from .tools_support import Tools_Support  # type: ignore
from .qi_unipa_2_controller import RobotController #type: ignore
import cv2
import numpy as np
import rclpy
import json
import logging
import math
from datetime import datetime 
import time

tools_support = None # Questa diventerà global (viene assegnata sulla funzione di factoring finale)
logger = None # Questa diventerà global (viene assegnata sulla funzione di factoring finale)




class RobotBaseTool(BaseTool):
    """Classe base per tutti i tool del robot con configurazione Pydantic."""
    model_config = ConfigDict(arbitrary_types_allowed=True, extra='allow')
    



#=============================== CATEGORIA TOOL: VISION =================================

# ========================================
# TOOL: Analisi Ambiente con VLM
# ========================================
class AnalyzeEnvironmentInput(BaseModel):
    ''' descrive ciò che vede'''
    pass

class AnalyzeEnvironmentTool(RobotBaseTool):
    name: str = "AnalyzeEnvironment"
    description: str = (
        "Analizza l'ambiente usando camera e VLM. Rileva oggetti, posizioni e coordinate precise. "
        "\n\n"
        " USA PER:\n"
        "- 'Cosa vedi?'\n"
        "- 'Descrivi l'ambiente'\n"
        "- 'Dove si trova il letto?'\n"
        "- 'Ci sono oggetti nella stanza?'\n"
        "\n"
        "️ OUTPUT ALL'UTENTE:\n"
        "Dai SOLO un elenco semplice degli oggetti con brevissima descrizione.\n"
        "FORMATO: 'Vedo: sedia blu, scrivania in legno, letto matrimoniale, armadio grigio'\n"
        "A seguire nel risultato vedrai la sezione 'suggested_action' che sarebbero: attività, ricette o attività fisiche" \
        "da proporre all'utente in base agli oggetti che sono stati rilevati, fai quindi una proposta all'utente per ogni oggetto" \
        "ad esempio se c'è un computer nella stanza, troverai nel report le attività 'guardare un film' e 'ascoltare musica' e quindi" \
        "proponile all'utente con formule del tipo 'a proposito, dato che c'è un computer perché non guardiamo un film?' oppure " \
        "'ehi c'è una sedia, perché non facciamo un po di stretching?'"
        "\n"
        " NON DIRE:\n"
        "- Coordinate numeriche (x, y, z, theta, distanza)\n"
        "- Posizioni tecniche ('centro-destra a 2.5m')\n"
        "- Descrizioni lunghe per ogni oggetto\n"
        "- Riassunto finale dell'ambiente\n"
        "- Elenco azioni proposte"
        "\n"
        " DIRE:\n"
        "- Solo nomi oggetti + colore/materiale (es: 'sedia rossa', 'tavolo in legno')\n"
        "- Se chiesto 'dove', rispondi: 'Il letto è sulla tua destra' (NO coordinate)"
        "- Proponi attività all'utente in base alle suggested action"
    )
    args_schema: Type[BaseModel] = AnalyzeEnvironmentInput
    
    metadata: Optional[Dict[str, Any]] = {
        "category": "vision",
        "required_tools": [],
        "execution_time": "long",
        "invalidates": ["self"]
    }

#Attenzione: use_vlm_on_mock=True implica l'uso reale del VLM anche 
# in modalità mock quindi assicurarsi di disttivarlo dopo aver completato i test 
    def __init__(self, agent_node, image_client, position_client, set_joint_client, mock_mode=False, use_vlm_on_mock=True):
        """
        Args:
            logger: Logger per debug
            agent_node: Agent Node ROS2 (per spin_until_future_complete)
            image_client: Client GetImage già creato dall'Agent
            position_client: Client GetPosition già creato dall'Agent
            set_joint_client: Client SetJointAngles già creato dall'Agent
            mock_mode: Se True, usa dati simulati
        """


        super().__init__()
        self.logger = agent_node.get_logger()
        self.agent_node = agent_node
        self.image_client = image_client
        self.position_client = position_client
        self.set_joint_client = set_joint_client
        self.mock_mode = mock_mode
        self.use_vlm_on_mock=use_vlm_on_mock
        
        # Istanza Tools_Support
        self.tools_support = agent_node.tools_support


    def _run(self, obj_name: str = "") -> str:
        """
        obj_name: (opzionale) nome oggetto specifico da cercare.
        Esempi: "letto", "sedia", "tavolo"
        Lascia vuoto per analisi completa ambiente.
        """
        try:
            self.logger.info(" Avvio AnalyzeEnvironment...")
            
            #  CHECK CACHE
            if hasattr(self.agent_node, 'memory') and self.agent_node.memory:
                cached_env = self.agent_node.memory.get_cached_data("environment")
                if cached_env:
                    self.logger.info("[TOOL-ANALYZE-ENV]  Cache HIT")
                    return cached_env
            
            #  ESEGUI ANALISI (analyze_environment già formatta tutto!)
            self.logger.info("[TOOL-ANALYZE-ENV] Cache MISS → analisi reale")
            result = self.tools_support.analyze_environment(
                node=self.agent_node,
                image_client=self.image_client,
                position_client=self.position_client,
                set_joint_client=self.set_joint_client,
                #logger=self.logger,
                mock_mode=self.mock_mode,
            )
            
            if result is None:
                return " Errore: analisi ambientale fallita"
            
            #  SALVA CACHE e RESTITUISCI
            if hasattr(self.agent_node, 'memory') and self.agent_node.memory:
                self.agent_node.memory.set_cache_environment_analysis(result)
                self.logger.info("[TOOL-ANALYZE-ENV]  Salvato in cache")
            
            return result  # ← NIENTE formattazione qui!
            
        except Exception as e:
            self.logger.error(f" AnalyzeEnvironment: {str(e)}")
            return f" Errore analisi ambiente: {str(e)}"






# ========================================
# INPUT SCHEMA
# ========================================


class TrackerInput(BaseModel):
    operation: Literal["get_coordinates", "get_emotion", "start_tracking", "stop_tracking"] = Field(
        description=(
            "Operazione:\n"
            "- 'get_coordinates': Ottieni posizione 3D persona (tracking automatico)\n"
            "- 'get_emotion': Rileva emozione da espressione facciale (tracking automatico)\n"
            "- 'start_tracking': Avvia tracking manuale continuo (Face/People/Sound)\n"
            "- 'stop_tracking': Ferma tracking manuale"
        )
    )
    
    target_name: Optional[str] = Field(
        default=None,
        description="[start_tracking] Face/People/Sound"
    )
    
    distance: Optional[float] = Field(
        default=3.0,
        description="[start_tracking] Distanza tracking in metri (default 3.0)"
    )


# ========================================
# TRACKER TOOL
# ========================================


class TrackerTool(RobotBaseTool):
    name: str = "Tracker"
    description: str = (
        "Gestisco tracking visivo, coordinate e rilevamento emozioni.\n\n"
        
        "GET_COORDINATES: Ottengo posizione 3D persona davanti (x, y, z, distanza, orientamento). "
        "Frame ROBOT: origine al mio centro. Gestisco tracking automaticamente (People).\n\n"
        
        "GET_EMOTION: Rilevo emozione da espressione facciale (happy/sad/angry/surprised/neutral) "
        "con confidenza 0-1. Gestisco tracking automaticamente (Face).\n\n"
        
        "START_TRACKING: Avvio tracking manuale continuo su Face/People/Sound. "
        "Uso solo per seguire qualcuno continuamente senza rilevare dati.\n\n"
        
        "STOP_TRACKING: Fermo tracking manuale in corso."
    )
    args_schema: Type[BaseModel] = TrackerInput
    
    metadata: Optional[Dict[str, Any]] = {
        "category": "vision",
        "required_tools": [],
        "execution_time": "medium",
        "invalidates": []
    }
    
    
    def __init__(self, agent_node, robot_controller):
        super().__init__()
        self.logger = agent_node.get_logger()
        self.agent_node = agent_node
        self.robot_controller = robot_controller
    
    
    def _run(
        self, 
        operation: str,
        target_name: Optional[str] = None,
        distance: Optional[float] = 3.0
    ) -> str:
        """Esegui operazione tracker"""
        
        try:
            if operation == "get_coordinates":
                return self._get_coordinates()
            
            elif operation == "get_emotion":
                return self._get_emotion()
            
            elif operation == "start_tracking":
                if target_name is None:
                    return " target_name richiesto (Face/People/Sound)"
                return self._start_tracking(target_name, distance)
            
            elif operation == "stop_tracking":
                return self._stop_tracking()
            
            else:
                return (
                    f" Operazione '{operation}' non valida. "
                    f"Usa: get_coordinates, get_emotion, start_tracking, stop_tracking"
                )
        
        except Exception as e:
            self.logger.error(f" Errore Tracker [{operation}]: {str(e)}")
            return f" Errore '{operation}': {str(e)}"
    
    
    # ========================================
    # OPERAZIONI
    # ========================================
    
    def _get_coordinates(self) -> str:
        """
        Ottieni coordinate persona (tracking automatico People).
        Service gestisce start/stop tracking automaticamente.
        """
        result = self.robot_controller.call_get_tracked_subject_coordinates()
        
        if result is None:
            return " Errore servizio coordinate (timeout)"
        
        if not result['success']:
            return f" Nessuna persona rilevata: {result.get('message', 'Unknown')}"
        
        output = (
            f" Coordinate acquisite:\n"
            f" x: {result['x']:.2f}m, y: {result['y']:.2f}m, z: {result['z']:.2f}m\n"
            f" Distanza: {result['distance']:.2f}m\n"
            f" Theta: {result['theta']:.2f} rad\n"
            f" Target: {result['target_name']}"
        )
        
        self.logger.info(
            f" Coordinate: ({result['x']:.2f}, {result['y']:.2f}, {result['z']:.2f})m"
        )
        
        return output
    
    
    def _get_emotion(self) -> str:
        """
        Rileva emozione (tracking automatico Face).
        Service gestisce start/stop tracking automaticamente.
        """
        result = self.robot_controller.call_get_emotion()
        
        if result is None:
            return " Errore servizio emozione (timeout)"
        
        if result['emotion'] == 'error':
            return " Errore rilevamento emozione (nessun volto rilevato?)"
        
        confidence_percent = result['confidence'] * 100
        
        emotion_emoji = {
            'happy': '',
            'sad': '',
            'angry': '',
            'surprised': '',
            'neutral': '',
            'fear': '',
            'disgust': '',
            'unknown': ''
        }
        emoji = emotion_emoji.get(result['emotion'], '')
        
        output = (
            f" Emozione rilevata:\n"
            f"{emoji} {result['emotion']} (confidenza: {confidence_percent:.0f}%)"
        )
        
        self.logger.info(f" Emozione: {result['emotion']} ({confidence_percent:.0f}%)")
        
        return output
    
    
    def _start_tracking(self, target_name: str, distance: float) -> str:
        """
        Avvia tracking manuale continuo.
        Usa questo SOLO per tracking persistente (es. seguire persona).
        Per rilevare emozione/coordinate usa get_emotion/get_coordinates.
        """
        # Validazione
        valid_targets = ["Face", "People", "Sound"]
        if target_name not in valid_targets:
            return f" Target invalido. Usa: {', '.join(valid_targets)}"
        
        # Limita distanza
        distance = max(0.5, min(5.0, distance))
        
        # Chiama service start_tracking
        result = self.robot_controller.call_start_tracking(target_name, distance)
        
        if result is None:
            return " Errore servizio start_tracking (timeout)"
        
        if result['success']:
            self.logger.info(f" Tracking '{target_name}' avviato")
            return (
                f" Tracking '{target_name}' avviato\n"
                f" Distanza: {distance:.1f}m\n"
                f" Target attivo: {result['active_target']}"
            )
        else:
            return f" Errore avvio tracking: {result['message']}"
    
    
    def _stop_tracking(self) -> str:
        """
        Ferma tracking manuale in corso.
        """
        # Chiama service stop_tracking
        result = self.robot_controller.call_stop_tracking()
        
        if result is None:
            return " Errore servizio stop_tracking (timeout)"
        
        if result['success']:
            self.logger.info(" Tracking fermato")
            return " Tracking fermato"
        else:
            return f" Errore stop tracking: {result['message']}"
    
    
    async def _arun(
        self,
        operation: str,
        target_name: Optional[str] = None,
        distance: Optional[float] = 2.0
    ) -> str:
        """Versione asincrona"""
        return self._run(operation, target_name, distance)



# Servizio getImage
# Input schema per il tool: GetImage
class GetImageInput(BaseModel):
    camera_index: int = 0
    resolution: int = 2
    file_name: str = None  # Nuovo parametro opzionale per nome file personalizzato

class GetImageTool(RobotBaseTool):
    name: str = "GetImage"
    description: str = (
        "Scatta una foto con la camera di Pepper.\n"
        "camera_index: 0=camera superiore (frontale), 1=camera inferiore (default: 0)\n"
        "resolution: 1=QVGA(320x240), 2=VGA(640x480), 3=4VGA(1280x960), 4=HD(2560x1920) (default: 2)\n"
        "file_name: nome file opzionale per salvataggio immagine "
    )
    args_schema: Type[BaseModel] = GetImageInput

    metadata: Optional[Dict[str, Any]] = {
        "category": "vision",
        "required_tools": [],
        "execution_time": "medium",
        "invalidates": ["self"]
    }


    def __init__(self, robot_controller):
        super().__init__()
        self.robot_controller = robot_controller

    def _run(self, camera_index: int = 0, resolution: int = 2, file_name: str = None) -> str:
        """
        Acquisisce un'immagine dalla camera di Pepper.
        Se file_name è specificato, il service salva l'immagine con quel nome.
        """
        result = self.robot_controller.call_get_image(camera_index, resolution, file_name)

        if result["success"]:
            # L'LLM framework gestirà l'immagine base64 contenuta in result["image_data"]
            return result
        else:
            return f"Errore: {result['message']}"






#=============================== CATEGORIA TOOL: MOTION =================================


# ============================================
# TOOL UNIFICATO (giunti + mani)
# ============================================

class SetJointAnglesInput(BaseModel): #ATTENZIONE: Gestisce sia giunti che mani
    """Input schema semplificato - solo linguaggio naturale"""
    user_command: str = Field(
        description=(
            "Comando movimento in linguaggio naturale. "
            "Esempi: 'alza il braccio destro', 'apri la mano sinistra', "
            "'guarda a sinistra', 'piega il gomito destro', 'saluta con la mano', "
            "'chiudi entrambe le mani', 'apri mano destra'"
        )
    )


class SetJointAnglesTool(RobotBaseTool): #ATTENZIONE: Gestisce sia giunti che mani
    name: str = "SetJointAngles"
    description: str = """ MUOVI ARTICOLAZIONI E MANI DEL ROBOT

Esegue movimenti su braccia, mani, testa, gambe usando linguaggio naturale.

QUANDO USARE:
 Muovere parti del corpo specifiche (braccia, testa, gambe)
 Aprire/chiudere mani
 Eseguire gesti combinati (es: "saluta con mano aperta")
 Posizionare robot per task

 NON USARE PER:
- Navigazione (usa NavigateToPosition)
- Parlare (usa Talk)
- Analisi ambiente (usa AnalyzeEnvironment)

ESEMPI COMANDI VALIDI:
- "alza il braccio destro"
- "apri la mano sinistra"
- "chiudi entrambe le mani"
- "guarda in basso"
- "piega il gomito sinistro"
- "saluta con la mano destra aperta"
- "gira la testa a sinistra"
- "annuisci"

INPUT RICHIESTO:
- user_command: Comando in linguaggio naturale (ESATTO come detto dall'utente)

IMPORTANTE:
- Passa il comando ESATTAMENTE come ricevuto
- Il sistema traduce automaticamente in movimenti tecnici
- Gestisce sia articolazioni che apertura/chiusura mani
- Se comando non interpretabile, riceverai suggerimento alternativo
"""
    args_schema: Type[BaseModel] = SetJointAnglesInput

    metadata: Optional[Dict[str, Any]] = {
        "category": "motion",
        "required_tools": [],
        "execution_time": "medium",
        "invalidates": []
    }


    def __init__(self, robot_controller, tools_support):
        super().__init__()
        self.robot_controller = robot_controller
        self.tools_support = tools_support

    def _run(self, user_command: str) -> str:
        """
        Esegue movimento interpretando comando con LLM specializzato.
        
        Flusso:
        1. LLM kinematics interpreta comando → parametri tecnici (giunti + mani)
        2. Se interpretabile: esegue movimento sul robot
        3. Se non interpretabile: ritorna messaggio con spiegazione
        4. Ritorna risultato all'Agent
        """
        try:
            self.robot_controller.node.get_logger().info(
                f"[TOOL-SETJOINT] SetJointAngles - Comando: '{user_command}'"
            )
            
            # ========================================
            # STEP 1: Interpreta comando (giunti + mani)
            # ========================================
            params = self.tools_support.llm_joint_movement_interpreter(user_command)
            
            # ========================================
            # STEP 1.5: GESTIONE FALLBACK
            # ========================================
            if "error" in params and params["error"] == "not_interpretable":
                reason = params.get("reason", "Comando non riconosciuto")
                suggestion = params.get("suggestion", "")
                
                self.robot_controller.node.get_logger().warning(
                    f"[TOOL-SETJOINT] Comando non interpretabile: {reason}"
                )
                
                fallback_msg = f" Non posso eseguire '{user_command}'.\n\n"
                fallback_msg += f"Motivo: {reason}"
                
                if suggestion:
                    fallback_msg += f"\n\n Suggerimento: {suggestion}"
                
                return fallback_msg
            
            # ========================================
            # STEP 2: Separa giunti da mani
            # ========================================
            joint_names = []
            joint_angles = []
            hand_commands = []  # Lista di (hand_name, open/close)
            
            for name, angle in zip(params['names'], params['angles']):
                if name in ['LHand', 'RHand']:
                    # È una mano → estrai comando
                    hand_commands.append({
                        'hand': name,
                        'fun': int(angle)  # 0=apri, 1=chiudi
                    })
                else:
                    # È un giunto normale
                    joint_names.append(name)
                    joint_angles.append(angle)
            
            self.robot_controller.node.get_logger().info(
                f"[TOOL-SETJOINT] Giunti: {joint_names}, Mani: {[h['hand'] for h in hand_commands]}"
            )
            
            # ========================================
            # STEP 3: Esegue movimenti
            # ========================================
            results = []
            
            # 3a. Esegui movimenti giunti (se presenti)
            if joint_names:
                self.robot_controller.node.get_logger().info(
                    f"[TOOL-SETJOINT] Esecuzione giunti: names={joint_names}, "
                    f"angles={joint_angles}, speed={params['speed']}"
                )
                
                response = self.robot_controller.call_set_joint_angles(
                    names=joint_names,
                    angles=joint_angles,
                    speed=params['speed']
                )
                
                if response is None:
                    results.append(" Errore: nessuna risposta dal servizio set_joint_angles")
                elif response.success:
                    joints_moved = ", ".join(joint_names)
                    results.append(f" Giunti mossi: {joints_moved}")
                else:
                    results.append(f" Errore giunti: {response.message}")
            
            # 3b. Esegui comandi mani (se presenti)
            for hand_cmd in hand_commands:
                hand_name = hand_cmd['hand']
                fun = hand_cmd['fun']
                
                self.robot_controller.node.get_logger().info(
                    f"[TOOL-SETJOINT] Esecuzione mano: {hand_name}, fun={fun}"
                )
                
                response = self.robot_controller.call_set_hand(hand_name, fun)
                
                if response is None:
                    results.append(f" Errore: nessuna risposta per {hand_name}")
                elif response.success:
                    action = "aperta" if fun == 0 else "chiusa"
                    results.append(f" {hand_name}: {action}")
                else:
                    results.append(f" Errore {hand_name}: {response.message}")
            
            # ========================================
            # STEP 4: Ritorna risultato combinato
            # ========================================
            if not results:
                return "️ Nessuna azione eseguita"
            
            return "\n".join(results)
        
        except ValueError as e:
            # Errore interpretazione LLM
            self.robot_controller.node.get_logger().error(f"[TOOL-SETJOINT] Errore interprete: {e}")
            return (
                f" Errore interpretazione comando.\n\n"
                f"Dettaglio tecnico: {str(e)}\n\n"
                f" Prova a riformulare il comando in modo più chiaro "
                f"(es: 'alza il braccio destro', 'apri mano sinistra')"
            )
        
        except Exception as e:
            # Errore generico
            import traceback
            self.robot_controller.node.get_logger().error(
                f"[TOOL-SETJOINT] Errore: {e}\n{traceback.format_exc()}"
            )
            return f" Errore sistema: {str(e)}"

    async def _arun(self, user_command: str) -> str:
        """Versione async del tool"""
        return self._run(user_command)


# ========================================
# INPUT SCHEMA
# ========================================

class MotionInput(BaseModel):
    operation: Literal["set_posture", "play_animation", "point_object", "set_state"] = Field(
        description=(
            "Operazione:\n"
            "- 'set_posture': Assumi postura predefinita (Stand/Crouch/StandInit)\n"
            "- 'play_animation': Esegui animazione predefinita (wave/hello/yes/no/happy/thinking/explain/shrug/bow/point/dance/celebrate)\n"
            "- 'point_object': Indica oggetto alzando braccio destro\n"
            "- 'set_state': Sveglia/riposa motori (0=rest, 1=wake)"
        )
    )
    
    # Parametri set_posture
    posture_name: Optional[str] = Field(
        default=None,
        description="[set_posture] Stand/Crouch/StandInit"
    )
    speed: Optional[float] = Field(
        default=0.3,
        description="[set_posture] Velocità 0.0-1.0"
    )
    
    # Parametri play_animation
    animation_type: Optional[str] = Field(
        default=None,
        description=(
            "[play_animation] Animazioni disponibili:\n"
            "- Saluti: wave, hello\n"
            "- Conferme: yes, nod, no\n"
            "- Emozioni: happy, thinking\n"
            "- Comunicazione: explain, shrug, point\n"
            "- Cortesia: bow\n"
            "- Festeggiamento: dance, celebrate"
        )
    )
    
    # Parametri set_state
    state: Optional[int] = Field(
        default=None,
        description="[set_state] 0=rest (riposa), 1=wake (sveglia)"
    )


# ========================================
# MOTION TOOL
# ========================================


class MotionTool(RobotBaseTool):
    name: str = "Motion"
    description: str = (
        "Gestisco posture, animazioni predefinite e gesti.\n\n"
        
        "SET_POSTURE: Assumo postura predefinita (Stand/Crouch/StandInit). "
        "Uso per prepararmi a task o riposare articolazioni.\n\n"
        
        "PLAY_ANIMATION: Eseguo animazioni native Pepper:\n"
        "  - Saluti: wave (saluto), hello (ciao)\n"
        "  - Conferme: yes/nod (sì), no (no)\n"
        "  - Emozioni: happy (felice), thinking (pensieroso)\n"
        "  - Comunicazione: explain (spiegare), shrug (non so), point (indicare)\n"
        "  - Cortesia: bow (inchino)\n"
        "  - Festeggiamento: dance (ballo), celebrate (esultanza)\n"
        "Uso per comunicazione non verbale ed espressività.\n\n"
        
        "POINT_OBJECT: Indico oggetto alzando braccio destro a 30° con palmo avanti. "
        "Uso per attirare attenzione su oggetto specifico.\n\n"
        
        "SET_STATE: Sveglio (1) o riposo (0) motori. "
        "Uso per risparmiare energia o riattivare movimento."
    )
    args_schema: Type[BaseModel] = MotionInput
    
    metadata: Optional[Dict[str, Any]] = {
        "category": "motion",
        "required_tools": [],
        "execution_time": "medium",
        "invalidates": []
    }
    
    
    def __init__(self, agent_node, robot_controller):
        super().__init__()
        self.logger = agent_node.get_logger()
        self.agent_node = agent_node
        self.robot_controller = robot_controller
    
    
    def _run(
        self,
        operation: str,
        posture_name: Optional[str] = None,
        speed: Optional[float] = 0.3,
        animation_type: Optional[str] = None,
        state: Optional[int] = None
    ) -> str:
        """Esegui operazione motion"""
        
        try:
            if operation == "set_posture":
                return self._set_posture(posture_name, speed)
            
            elif operation == "play_animation":
                return self._play_animation(animation_type)
            
            elif operation == "point_object":
                return self._point_object()
            
            elif operation == "set_state":
                return self._set_state(state)
            
            else:
                return (
                    f" Operazione '{operation}' non valida. "
                    f"Usa: set_posture, play_animation, point_object, set_state"
                )
        
        except Exception as e:
            self.logger.error(f" Errore Motion [{operation}]: {str(e)}")
            return f" Errore '{operation}': {str(e)}"
    
    
    # ========================================
    # OPERAZIONI
    # ========================================
    
    def _set_posture(self, posture_name: Optional[str], speed: float) -> str:
        """Assumi postura predefinita"""
        if posture_name is None:
            return " posture_name richiesto (Stand/Crouch/StandInit)"
        
        # Validazione
        valid_postures = ["Stand", "Crouch", "StandInit"]
        if posture_name not in valid_postures:
            return f" Postura invalida. Usa: {', '.join(valid_postures)}"
        
        # Limita velocità (max 0.4 per sicurezza)
        speed = max(0.1, min(0.4, speed))
        
        result = self.robot_controller.call_set_posture(posture_name, speed)

        if result is None:
            return " Errore servizio posture"
                
        #time.sleep(0.5)  # PAdding temporale

        if result.success:
            self.logger.info(f" Postura: {posture_name} (speed: {speed})")
            return f" Postura '{posture_name}' assunta"
        else:
            return f" Errore postura: {result.message}"
    
    
    def _play_animation(self, animation_type: Optional[str]) -> str:
        """Esegui animazione predefinita NATIVA"""
        if animation_type is None:
            return (
                " animation_type richiesto. Disponibili:\n"
                "- Saluti: wave, hello\n"
                "- Conferme: yes, nod, no\n"
                "- Emozioni: happy, thinking\n"
                "- Comunicazione: explain, shrug, point\n"
                "- Cortesia: bow\n"
                "- Festeggiamento: dance, celebrate"
            )
        
        # Validazione (13 animazioni native)
        valid_animations = [
            "wave", "hello",           # Saluti
            "yes", "nod", "no",        # Conferme
            "happy", "thinking",        # Emozioni
            "explain", "shrug",         # Comunicazione
            "bow",                      # Cortesia
            "point",                    # Indicare
            "dance", "celebrate"        #  NUOVE: Festeggiamento
        ]
        
        if animation_type not in valid_animations:
            return (
                f" Animazione '{animation_type}' non supportata.\n"
                f"Disponibili: {', '.join(valid_animations)}"
            )
        
        result = self.robot_controller.call_play_animation(animation_type)
                
        #time.sleep(0.5)  # PAdding temporale


        if result is None:
            return " Errore servizio animazione"
        
        if result.success:
            self.logger.info(f" Animazione nativa: {animation_type}")
            return f" Animazione '{animation_type}' completata"
        else:
            return f" Errore animazione: {result.message}"
        
        
    def _point_object(self) -> str:
        """Indica oggetto con braccio destro + apertura mano"""
        
        # ========================================
        # 1. CHIUDI MANO (preparazione)
        # ========================================
        self.logger.info("[Motion] Chiudo mano destra...")
        hand_result = self.robot_controller.call_set_hand(hand='RHand', fun=0)

        if hand_result is None or not hand_result.success:
            self.logger.warning(" Mano non chiusa, continuo comunque")
        
        #time.sleep(0.5)  # Attendi chiusura
        
        # ========================================
        # 2. MUOVI BRACCIO (pointing position)
        # ========================================
        names = [
            "RShoulderPitch",
            "RShoulderRoll",
            "RElbowRoll",
            "RElbowYaw",
            "RWristYaw"
        ]
        
        # Angoli ottimizzati per pointing chiaro
        angles = [
            0.8,    # Shoulder Pitch: braccio alzato (~46°)
            -0.4,   # Shoulder Roll: verso esterno (~-23°)
            0.7,    # Elbow Roll: gomito piegato (~40°)
            0.7,    # Elbow Yaw: polso orientato (~40°)
            1.7     # Wrist Yaw: punta verso oggetto (~97°)
        ]
        
        self.logger.info("[TOOLS-MOTION] Muovo braccio in posizione pointing...")
        joint_result = self.robot_controller.call_set_joint_angles(names, angles, 0.3)
        
        # ========================================
        # 3. ATTENDI MOVIMENTO COMPLETO
        # ========================================
        #time.sleep(2.0)  # Tempo movimento (speed 0.3 → ~3s per completare)
        
        # ========================================
        # 4. APRI MANO (enfasi pointing)
        # ========================================
        self.logger.info("[TOOLS-MOTION] Apro mano per indicare oggetto...")
        hand_result = self.robot_controller.call_set_hand(hand='RHand', fun=0)
        
        #time.sleep(0.3)  # Stabilizza apertura
        
        # ========================================
        # 5. CONFERMA SUCCESSO
        # ========================================
        self.logger.info(" Pointing completo")
        return "Sto indicando l'oggetto con il braccio destro aperto!"


    
    def _set_state(self, state: Optional[int]) -> str:
        """Sveglia/riposa motori"""
        if state is None:
            return " state richiesto (0=rest, 1=wake)"
        
        if state not in [0, 1]:
            return " State invalido. Usa: 0 (rest) o 1 (wake)"
        
        result = self.robot_controller.call_set_state(state)
                
        #time.sleep(0.5)  # PAdding temporale


        if result is None:
            return " Errore servizio state"
        
        if result.success:
            action = "svegliato" if state == 1 else "a riposo"
            self.logger.info(f" Robot {action}")
            return f" Robot {action}"
        else:
            return f" Errore state: {result.message}"
    
    
    async def _arun(
        self,
        operation: str,
        posture_name: Optional[str] = None,
        speed: Optional[float] = 0.3,
        animation_type: Optional[str] = None,
        state: Optional[int] = None
    ) -> str:
        """Versione asincrona"""
        return self._run(
            operation, posture_name, speed, animation_type, state
        )






#=============================== CATEGORIA TOOL: MOBILITY =================================


# Action Moving
#(NB: THETA POSITIVO-> SINISTRA; THETA NEGATIVO-> DESTRA)
# Input schema per il tool: Moving
class MovingInput(BaseModel):
    x: float = Field(description="Coordinata X di destinazione (metri)")
    y: float = Field(description="Coordinata Y di destinazione (metri)")
    theta: float = Field(description="Orientamento finale theta (radianti) che va da -3.14 a +3.14 rad")


# Tool che wrappa l'action Moving
class MovingTool(RobotBaseTool):
    name: str = "Moving"
    description: str = "Azione per camminare verso una posizione specifica con orientamento angolare theta" \
                       "A differenza di navigation NON include l'obstacle avoiance"
    args_schema: Type[BaseModel] = MovingInput

    metadata: Optional[Dict[str, Any]] = {
        "category": "mobility",
        "required_tools": [],
        "execution_time": "long",
        "invalidates": ["vision"]
    }

    
    def __init__(self, agent_node, robot_controller):
        super().__init__()
        self.robot_controller = robot_controller
        self.agent_node=agent_node
        self.memory=agent_node.memory


    def _run(self, x: float, y: float, theta: float) -> str:
        result = self.robot_controller.send_moving_action(x, y, theta)
        
        # ========================================
        # ️ INVALIDA CACHE AMBIENTE (posizione cambiata!)
        # ========================================
        if self.memory:
            self.memory.clear_cache(cache_type="environment")
        
        if result is None:
            return "Errore: nessuna risposta dall'action moving"
        if hasattr(result, 'success') and result.success:
            return f"Movimento completato con successo verso posizione ({x}, {y}, {theta})"
        else:
            return "Errore durante l'esecuzione del movimento"



# Action Walking
# (NB: Come Moving, THETA POSITIVO-> SINISTRA; THETA NEGATIVO-> DESTRA)
# MA con OBSTACLE AVOIDANCE via sonar (soglia 10cm, step 25cm, recovery 20cm)

# Input schema per il tool: Walking
class WalkingInput(BaseModel):
    x: float = Field(description="Coordinata X di destinazione (metri)")
    y: float = Field(description="Coordinata Y di destinazione (metri)")
    theta: float = Field(description="Orientamento finale theta (radianti) che va da -3.14 a +3.14 rad")


# Tool che wrappa l'action Walking
class WalkingTool(RobotBaseTool):
    name: str = "Walking"
    description: str = (
        "Cammina verso posizione (x, y) con rotazione iniziale theta. "
        "INCLUDE obstacle avoidance: evita ostacoli <10cm con manovre laterali automatiche. "
        "Usa per ambienti con persone/mobili. Più sicuro di Moving ma più lento (step 25cm). "
        "x=avanti/indietro, y=sinistra/destra, theta=rotazione iniziale (-π a +π)."
    )

    args_schema: Type[BaseModel] = WalkingInput

    metadata: Optional[Dict[str, Any]] = {
        "category": "mobility",
        "required_tools": ['AnalyzeEnvironment'],
        "execution_time": "long",
        "invalidates": ["vision"]
    }



    def __init__(self, agent_node, robot_controller):
        super().__init__()
        self.robot_controller = robot_controller
        self.agent_node=agent_node
        self.memory=agent_node.memory


    def _run(self, x: float, y: float, theta: float) -> str:
        result = self.robot_controller.send_walking_action(x, y, theta)
        
        # ========================================
        # ️ INVALIDA CACHE AMBIENTE (posizione cambiata!)
        # ========================================
        if self.memory:
            self.memory.clear_cache(cache_type="environment")
        
        if result is None:
            return "Errore: nessuna risposta dall'action walking"
        
        if hasattr(result, 'success') and result.success:
            # Successo - messaggio dettagliato
            msg = f"Movimento completato con successo verso posizione ({x:.2f}, {y:.2f}, {theta:.3f}). "
            msg += f"Distanza percorsa: {result.distance_covered:.2f}m. "
            
            if result.obstacles_detected > 0:
                msg += f"Superati {result.obstacles_detected} ostacoli con {result.recovery_attempts} tentativi di evasione. "
            else:
                msg += "Percorso libero, nessun ostacolo rilevato. "
            
            return msg
        else:
            # Fallimento - messaggio con motivo
            reason_map = {
                "obstacle_blocked": "Bloccato da ostacolo insuperabile",
                "timeout": "Timeout raggiunto (5 minuti)",
                "error": "Errore durante l'esecuzione",
                "incomplete": "Movimento incompleto (< 80% della distanza)"
            }
            
            reason_text = reason_map.get(result.reason, result.reason)
            msg = f"Movimento fallito: {reason_text}. "
            
            if hasattr(result, 'distance_covered'):
                msg += f"Distanza percorsa: {result.distance_covered:.2f}m. "
            
            if hasattr(result, 'obstacles_detected') and result.obstacles_detected > 0:
                msg += f"Rilevati {result.obstacles_detected} ostacoli, {result.recovery_attempts} tentativi di evasione."
            
            return msg





#=============================== CATEGORIA TOOL: ROBOT_STATE =================================

class RobotStateInput(BaseModel):
    sensor_type: str = Field(
        default="all",
        description=(
            "Tipo di sensore da leggere: 'battery', 'imu', 'sonar', 'bumper', "
            "'hand_touch', 'head_touch', 'position', o 'all' per tutti i sensori"
        )
    )


class RobotStateTool(RobotBaseTool):
    """Tool per leggere i propri sensori interni (dati sempre aggiornati dal topic)"""
    #NB: Non è necessario salvataggio in cache per questo tool perché i dati sono continuamente
    # pubblicati nel topic unificato dove ci sono tutti. Il tool permette di ricevere dati specifici o tutti.
    name: str = "RobotStateTool"
    description: str = (
    """Ottieni dati dai tuoi sensori interni (aggiornati in tempo reale).

    Input:
    sensor_type (str): "battery", "imu", "sonar", "bumper", "hand_touch", "head_touch", "position", "all"

    Quando usare:
    - "Qual è la carica della batteria?" → sensor_type="battery"
    - "C'è un ostacolo?" → sensor_type="sonar"
    - "Mi sto inclinando?" → sensor_type="imu"
    - "Qualcuno mi tocca?" → sensor_type="hand_touch" o "head_touch"
    - "Ho urtato qualcosa?" → sensor_type="bumper"
    - "Dove sono?"/"Qual è la mia posizione?" → sensor_type="position"
    - "Come sto?" → sensor_type="all"
    """)

    args_schema: Type[BaseModel] = RobotStateInput
    
    metadata: Optional[Dict[str, Any]] = {
        "category": "robot_state",
        "required_tools": [],
        "execution_time": "instant",  # ← Ora è istantaneo!
        "invalidates": []  # ← Non serve invalidare i dati sempre quelli più recenti ad ogni chiamata perché non c'è caching
    }
    
    def __init__(self, robot_controller, agent_node=None):
        """
        Args:
            robot_controller: Controller con latest_robot_state già popolato
            agent_node: Agent Node per logging (opzionale)
        """
        super().__init__()
        self.robot_controller = robot_controller
        self.agent_node = agent_node
    
    def _run(
        self, 
        sensor_type: Literal["battery", "imu", "sonar", "bumper", "hand_touch", "head_touch", "position", "all"] = "all"
    ) -> str:
        """
        Legge dati da latest_robot_state (già aggiornato dal topic).
        NO service calls, NO cache → dati sempre in tempo reale.
        """
        try:
            # ========================================
            #  LEGGE DA TOPIC (già aggiornato)
            # ========================================
            if not hasattr(self.robot_controller, 'latest_robot_state'):
                return " Errore: dati robot non disponibili (topic non attivo)"
            
            state_msg = self.robot_controller.latest_robot_state
            
            if state_msg is None:
                return " Errore: nessun dato ricevuto dal topic robot_state"
            
            # ========================================
            # ESTRAI DATI RICHIESTI
            # ========================================
            if sensor_type == "all":
                # Ritorna tutto in formato leggibile
                data = {
                    'timestamp': state_msg.timestamp,
                    'battery': {
                        'charge_percent': state_msg.battery_charge_percent,
                        'current_ampere': state_msg.battery_current_ampere,
                        'temperature': state_msg.battery_temperature,
                        'charging': state_msg.battery_charging
                    },
                    'imu': {
                        'accel_x': state_msg.imu_accel_x,
                        'accel_y': state_msg.imu_accel_y,
                        'accel_z': state_msg.imu_accel_z,
                        'gyro_x': state_msg.imu_gyro_x,
                        'gyro_y': state_msg.imu_gyro_y,
                        'gyro_z': state_msg.imu_gyro_z,
                        'angle_x': state_msg.imu_angle_x,
                        'angle_y': state_msg.imu_angle_y
                    },
                    'sonar': {
                        'front': state_msg.front_sonar,
                        'back': state_msg.back_sonar
                    },
                    'bumper': {
                        'right': state_msg.right_bumper,
                        'left': state_msg.left_bumper,
                        'back': state_msg.back_bumper
                    },
                    'hand_touch': {
                        'right': state_msg.right_hand_touch,
                        'left': state_msg.left_hand_touch
                    },
                    'head_touch': {
                        'front': state_msg.front_head_touch,
                        'middle': state_msg.middle_head_touch,
                        'rear': state_msg.rear_head_touch
                    }
                }
                
                if self.agent_node:
                    self.agent_node.get_logger().info("[RobotState]  Stato completo letto da topic")
                
                return str(data)
            
            elif sensor_type == "battery":
                data = {
                    'charge_percent': state_msg.battery_charge_percent,
                    'current_ampere': state_msg.battery_current_ampere,
                    'temperature': state_msg.battery_temperature,
                    'charging': state_msg.battery_charging
                }
                return str(data)
            
            elif sensor_type == "imu":
                data = {
                    'accel_x': state_msg.imu_accel_x,
                    'accel_y': state_msg.imu_accel_y,
                    'accel_z': state_msg.imu_accel_z,
                    'gyro_x': state_msg.imu_gyro_x,
                    'gyro_y': state_msg.imu_gyro_y,
                    'gyro_z': state_msg.imu_gyro_z,
                    'angle_x': state_msg.imu_angle_x,
                    'angle_y': state_msg.imu_angle_y
                }
                return str(data)
            
            elif sensor_type == "sonar":
                data = {
                    'front': state_msg.front_sonar,
                    'back': state_msg.back_sonar
                }
                return str(data)
            
            elif sensor_type == "bumper":
                data = {
                    'right': state_msg.right_bumper,
                    'left': state_msg.left_bumper,
                    'back': state_msg.back_bumper
                }
                return str(data)
            
            elif sensor_type == "hand_touch":
                data = {
                    'right': state_msg.right_hand_touch,
                    'left': state_msg.left_hand_touch
                }
                return str(data)
            
            elif sensor_type == "head_touch":
                data = {
                    'front': state_msg.front_head_touch,
                    'middle': state_msg.middle_head_touch,
                    'rear': state_msg.rear_head_touch
                }
                return str(data)
            
            elif sensor_type == "position":
                # Position non è nel topic, serve service call
                position = self.robot_controller.call_get_position()
                return str(position)
            
            else:
                return f" Sensor type '{sensor_type}' non riconosciuto"
        
        except Exception as e:
            if self.agent_node:
                self.agent_node.get_logger().error(f"[RobotState] Errore: {e}")
            return f" Errore lettura sensori: {str(e)}"




#=============================== CATEGORIA TOOL: KNOWLEDGE =================================

class KgInterpreterInput(BaseModel):
    """Input per KgInterpreterTool"""
    query: str = Field(
        ...,
        description="Comando naturale in italiano: 'Quali patologie ho?', 'Peso 78kg', 'Intolleranze Glutine'"
    )
    test_required: bool = Field(
        default=False, # Modificare qui e SULL'INPUT DELLA FUNZIONE per attivare o disattivare la modalità con test obbligatori
        description="True=blocca se test mancanti (produzione), False=permette tutto (demo/test)"
    )

class KgInterpreterTool(RobotBaseTool):
    """ KG INTERPRETER - Sostituisce 20+ tool KG con 1 solo!
    
    IDENTICO a SetJointAngles ma per Knowledge Graph.
    Input naturale → LLM specializzato → Funzione KG corretta.
    """
    name: str = "KgInterpreter"
    description: str = """\
         TOOL UNICO PER GESTIONE KNOWLEDGE GRAPH (sostituisce TUTTI i tool KG)

        ️ PREREQUISITI GERARCHICI:
        1. Utente registrato
        2. Test richiesti completati per accesso a dati specifici (oppure modalità required_test=False)
        3. TUTTI i 3 test (MiniCog, MUST, Mobilità) per ricette/attività

        Usa per QUALSIASI query/aggiornamento dati utente:

        **GET (lettura dati):**
        - "Quali patologie ho?"
        - "Peso e altezza attuali"
        - "Risultati test mobilità" 
        - "Ricette adatte a me"
        - "Quali attività posso fare?"

        **SET (aggiornamento dati):**
        - "Peso 78kg"
        - "Mi chiamo Mario Rossi"
        - "Patologie: Diabete, Ipertensione"
        - "Intolleranze: Glutine, Lattosio"

        L'LLM specializzato seleziona automaticamente la funzione corretta!
        """



    metadata: Optional[Dict[str, Any]] = {
        "category": "knowledge",
        "required_tools": [],
        "execution_time": "medium",
        "invalidates": []
    }
    
    def __init__(self, agent_node, tools_support):
        super().__init__()
        self.agent_node = agent_node
        self.tools_support = tools_support
        self.memory = agent_node.memory
        
    def _run(self, query: str, test_required: bool = False) -> str:# Modificare qui e SULL'INPUT DEL TOOL per attivare o disattivare la modalità con test obbligatori
        self.agent_node.get_logger().info(f"[KG_INTERPRETER] Query: '{query}' (test_required={test_required})")
        
        cache = self.agent_node.memory.get_cached_data("user_info")
        query_lower = query.lower()
        
        #  LIVELLO 1: REGISTRAZIONE SEMPRE OBBLIGATORIA
        if not cache["registrato"]:
            blocking_message = (
                "️ **UTENTE NON REGISTRATO**\n\n"
                "L'utente non è registrato nella sessione corrente.\n\n"
                "**AZIONI RICHIESTE:**\n"
                "1. Avvertirlo che serve la registrazione\n"
                "2. Chiedergli se vuole registrarsi tramite:\n"
                "   • Pagina web (RegisterUserTool)\n"
                "   • Vocalmente (KGInterpreter 'Registrazione utente')\n"
            )
            self.agent_node.get_logger().warning("[KG_INTERPRETER]  BLOCCO LIV1 - Utente NON registrato")
            return blocking_message
        
        #  LIVELLO 2: CONTROLLI TEST (SOLO SE test_required=True)
        if test_required:
            test_svolti = cache.get("test_svolti", [])
            has_minicog = "minicog" in test_svolti
            has_must = "must" in test_svolti
            has_mobilita = "mobilita" in test_svolti
            
            # Test MiniCog
            if any(keyword in query_lower for keyword in ["minicog", "test cognitivo", "testcognitivo"]):
                if not has_minicog:
                    blocking_message = (
                        " **TEST MINICOG MANCANTE**\n\n"
                        "Richiesta riguarda test cognitivo ma MiniCog non completato.\n\n"
                        "**AZIONI RICHIESTE:**\n"
                        "1. Avvertire utente che serve completare MiniCog\n"
                        "2. Chiedere se vuole fare il test\n"
                        "3. Tool: ExecuteTestTool('minicog')\n\n"
                        "**STOP qui fino al completamento MiniCog.**"
                    )
                    self.agent_node.get_logger().warning("[KG_INTERPRETER]  BLOCCO LIV2 - MiniCog mancante")
                    return blocking_message
            
            # Test MUST (nutrizionale)
            if any(keyword in query_lower for keyword in ["must", "test nutrizionale", "testnutrizionale"]):
                if not has_must:
                    blocking_message = (
                        " **TEST MUST MANCANTE**\n\n"
                        "Richiesta riguarda test nutrizionale ma MUST non completato.\n\n"
                        "**AZIONI RICHIESTE:**\n"
                        "1. Avvertire utente che serve completare MUST\n"
                        "2. Chiedere se vuole fare il test\n"
                        "3. Tool: ExecuteTestTool('must')\n\n"
                        "**STOP qui fino al completamento MUST.**"
                    )
                    self.agent_node.get_logger().warning("[KG_INTERPRETER]  BLOCCO LIV2 - MUST mancante")
                    return blocking_message
            
            # Test Mobilità
            if "mobilita" in query_lower or "mobilit" in query_lower:
                if not has_mobilita:
                    blocking_message = (
                        " **TEST MOBILITÀ MANCANTE**\n\n"
                        "Richiesta riguarda test mobilità ma non ancora completato.\n\n"
                        "**AZIONI RICHIESTE:**\n"
                        "1. Avvertire utente che serve completare test mobilità\n"
                        "2. Chiedere se vuole fare il test\n"
                        "3. Tool: ExecuteTestTool('mobilita')\n\n"
                        "**STOP qui fino al completamento Mobilità.**"
                    )
                    self.agent_node.get_logger().warning("[KG_INTERPRETER]  BLOCCO LIV2 - Mobilità mancante")
                    return blocking_message
            
            #  LIVELLO 3: TUTTI I 3 TEST PER RICETTE/ATTIVITÀ
            if any(keyword in query_lower for keyword in ["ricette", "ricetta", "attività", "attività fisiche", "esercizi", "attivita"]):
                if not all([has_minicog, has_must, has_mobilita]):
                    missing_tests = []
                    if not has_minicog: missing_tests.append("MiniCog")
                    if not has_must: missing_tests.append("MUST")
                    if not has_mobilita: missing_tests.append("Mobilità")
                    
                    blocking_message = (
                        f" **TEST MANCANTI PER RICETTE/ATTIVITÀ**\n\n"
                        f"Mancano: {', '.join(missing_tests)}\n\n"
                        f"**AZIONI RICHIESTE:**\n"
                        f"1. Avvertire utente che servono TUTTI i 3 test\n"
                        f"2. Chiedere quale test fare per primo\n"
                        f"3. Tool: ExecuteTestTool('{missing_tests[0].lower()}')\n\n"
                        f"**STOP qui fino al completamento di TUTTI i test.**"
                    )
                    self.agent_node.get_logger().warning(f"[KG_INTERPRETER]  BLOCCO LIV3 - Mancano test: {missing_tests}")
                    return blocking_message
        
        #  TUTTI I CONTROLLI SUPERATI - Procedi normalmente
        self.agent_node.get_logger().info("[KG_INTERPRETER]  TUTTI I CONTROLLI SUPERATI - Procedo con query")
        
        # Cache check per patologie/intolleranze (come prima)
        wants_patologie = "patologie" in query_lower
        wants_intolleranze = "intolleranze" in query_lower

        if wants_patologie and wants_intolleranze:
            if cache["patologie"] and cache["intolleranze"]:
                self.agent_node.get_logger().info("[KG_INTERPRETER]  CACHE HIT: patologie+intolleranze")
                pat_str = " | ".join(cache["patologie"])
                int_str = " | ".join(cache["intolleranze"])
                return f"Patologie+Intolleranze (CACHE):\n• Patologie: {pat_str}\n• Intolleranze: {int_str}"

        elif wants_patologie and cache["patologie"]:
            self.agent_node.get_logger().info("[KG_INTERPRETER]  CACHE HIT: patologie")
            return f"Patologie (CACHE): {' | '.join(cache['patologie'])}"

        elif wants_intolleranze and cache["intolleranze"]:
            self.agent_node.get_logger().info("[KG_INTERPRETER]  CACHE HIT: intolleranze")
            return f"Intolleranze (CACHE): {' | '.join(cache['intolleranze'])}"

        # Esecuzione normale LLM KG Interpreter
        try:
            result = self.tools_support.llm_kg_interpreter(user_command=query)
            
            if result.get("success"):
                func_name = result["function"]
                target = result["target"] 
                data = result["result"]
                
                if target in ["all", "anagrafica", "patologie", "intolleranze", "anagrafica_set", "patologie_set", "intolleranze_set"]:
                    self.update_cache(target, data, registrato=True)
                
                func_display = func_name.replace("KG_", "").upper()
                target_display = target.upper()
                
                if isinstance(data, dict):
                    if data.get("success") is not None:
                        message = data.get("message", str(data))
                        return f" **{target_display}** via `{func_display}`\n{message}"
                    else:
                        formatted = json.dumps(data, indent=2, ensure_ascii=False)
                        return f" **{target_display}** via `{func_display}`\nDati trovati:\n{formatted}"
                
                elif isinstance(data, list):
                    if data:
                        count = len(data)
                        preview = json.dumps(data[:3], indent=2, ensure_ascii=False)
                        if count > 3:
                            preview += f"\n... e altri {count-3} record"
                        return f" **{target_display}** via `{func_display}`\nTrovati {count} record:\n{preview}"
                    else:
                        return f"ℹ️ **{target_display}** via `{func_display}`\nNessun dato trovato"
                
                else:
                    return f" **{target_display}** via `{func_display}`\n{str(data)[:500]}"
            
            elif result.get("error") == "not_interpretable":
                reason = result.get("reason", "Comando non riconosciuto")
                suggestion = result.get("suggestion", "Prova: 'Quali patologie?', 'Peso 78kg'")
                return f" **Comando non capito**\n{reason}\n\n **Suggerimenti:** {suggestion}"
            
            else:
                return f" **Errore KG**\n{result.get('reason', 'Errore sconosciuto')}"
        
        except Exception as e:
            self.agent_node.get_logger().error(f"[KG_INTERPRETER] Errore critico: {e}")
            import traceback
            return f" **Errore sistema**\nErrore interno: {str(e)[:100]}\n{traceback.format_exc()[:200]}"
    
    
    def update_cache(self, target: str, data, registrato=False):
        """Aggiorna cache usando set_cache_user_info() compatibile con la struttura esistente."""
        if not hasattr(self.agent_node, 'memory') or not self.agent_node.memory:
            return

        # Valori di default
        nome = cognome = altezza = peso = None
        patologie = intolleranze = None

        try:
            # 1) Caso: target = "all" → payload completo da KG
            if target == "all":
                if isinstance(data, dict):
                    nome = data.get("nome")
                    cognome = data.get("cognome")
                    peso = data.get("peso")
                    altezza = data.get("altezza")

                    pat_list = data.get("patologie", [])
                    if isinstance(pat_list, list) and pat_list:
                        patologie = [
                            p.get("descrizione")
                            for p in pat_list
                            if isinstance(p, dict) and p.get("descrizione")
                        ]

                    int_list = data.get("intolleranze", [])
                    if isinstance(int_list, list) and int_list:
                        intolleranze = [
                            i.get("descrizione")
                            for i in int_list
                            if isinstance(i, dict) and i.get("descrizione")
                        ]

            # 2) Caso: solo anagrafica (nome, cognome, peso, altezza)
            elif target in ("anagrafica", "anagrafica_set"):
                if isinstance(data, dict):
                    # a) payload diretto
                    if target == "anagrafica":
                        nome = data.get("nome")
                        cognome = data.get("cognome")
                        peso = data.get("peso")
                        altezza = data.get("altezza")
                    # b) payload annidato sotto "data"
                    else:
                        inner = data.get("data", {})
                        if isinstance(inner, dict):
                            nome = inner.get("nome")
                            cognome = inner.get("cognome")
                            peso = inner.get("peso")
                            altezza = inner.get("altezza")

            # 3) Caso: solo patologie
            elif target in ("patologie", "patologie_set"):
                if target == "patologie":
                    # Lista diretta di patologie
                    if isinstance(data, list):
                        patologie = [
                            p.get("descrizione")
                            for p in data
                            if isinstance(p, dict) and p.get("descrizione")
                        ]
                    # Oggetto con campo "data"
                    elif isinstance(data, dict):
                        inner = data.get("data", {})
                        if isinstance(inner, dict):
                            # es. {"patologie_aggiunte": [...]}
                            raw = inner.get("patologie_aggiunte", [])
                            if isinstance(raw, list):
                                patologie = [
                                    p.get("descrizione")
                                    for p in raw
                                    if isinstance(p, dict) and p.get("descrizione")
                                ]
                else:  # "patologie_set"
                    if isinstance(data, dict):
                        inner = data.get("data", {})
                        if isinstance(inner, dict):
                            raw = inner.get("patologie_aggiunte", [])
                            if isinstance(raw, list):
                                patologie = [
                                    p.get("descrizione")
                                    for p in raw
                                    if isinstance(p, dict) and p.get("descrizione")
                                ]

            # 4) Caso: solo intolleranze
            elif target in ("intolleranze", "intolleranze_set"):
                if target == "intolleranze":
                    # Lista diretta di intolleranze
                    if isinstance(data, list):
                        intolleranze = [
                            i.get("descrizione")
                            for i in data
                            if isinstance(i, dict) and i.get("descrizione")
                        ]
                    # Oggetto con campo "data"
                    elif isinstance(data, dict):
                        inner = data.get("data", {})
                        if isinstance(inner, dict):
                            raw = inner.get("intolleranze_aggiunte", [])
                            if isinstance(raw, list):
                                intolleranze = [
                                    i.get("descrizione")
                                    for i in raw
                                    if isinstance(i, dict) and i.get("descrizione")
                                ]
                else:  # "intolleranze_set"
                    if isinstance(data, dict):
                        inner = data.get("data", {})
                        if isinstance(inner, dict):
                            raw = inner.get("intolleranze_aggiunte", [])
                            if isinstance(raw, list):
                                intolleranze = [
                                    i.get("descrizione")
                                    for i in raw
                                    if isinstance(i, dict) and i.get("descrizione")
                                ]

            # 5) Scrittura unica nella cache
            self.agent_node.memory.set_cache_user_info(
                nome=nome,
                cognome=cognome,
                altezza=altezza,
                peso=peso,
                patologie=patologie,
                intolleranze=intolleranze,
                registrato=registrato,
            )

            self.agent_node.get_logger().info(
                f"[KG_INTERPRETER]  Cache aggiornata per target '{target}'"
            )

        except Exception as e:
            self.agent_node.get_logger().warning(
                f"[KG_INTERPRETER] ️ Errore aggiornamento cache: {e}"
            )

    async def _arun(self, query: str) -> str:
        return self._run(query)




# =========================================================================
# Test Execution - Esecuzione Test Medici. Gestione tramite il supervisor (pepper_ai_interfaces) 
# =========================================================================
# Input schema per il tool: ExecuteTest
class ExecuteTestInput(BaseModel):
    test_type: str = Field(
        description=(
            "Tipo di test da eseguire. Valori ammessi: "
            "'minicog' (test cognitivo con memoria e orologio), "
            "'must' (test nutrizionale con BMI e perdita peso), "
            "'mobilita' (test mobilità con equilibrio e camminata)"
        )
    )
    user_id: str = Field(
        default="current_user",
        description="ID dell'utente che esegue il test (opzionale)"
    )

# Tool che wrappa l'esecuzione di test medici tramite Action
class ExecuteTestTool(RobotBaseTool):
    name: str = "ExecuteTest"
    description: str = (
        "Viene inviato un test medico completo tramite il Supervisor. "
        "Disponibili: test cognitivo (minicog), nutrizionale (must), mobilità fisica. "
        "Il test dura 5-10 minuti e ritorna i risultati con punteggi e valutazioni. "
        "️ REQUIRES: Utente registrato prima di eseguire test."
        "Usa questo tool quando l'utente richiede di fare o iniziare un test. "
        "ATTENZIONE: E' l'utente a completare il test NON tu"
    )
    args_schema: Type[BaseModel] = ExecuteTestInput

    metadata: Optional[Dict[str, Any]] = {
        "category": "knowledge",
        "required_tools": ['RegisterUser'],
        "execution_time": "long",
        "invalidates": ["self"]
    }

    def __init__(self, agent_node, tools_support):
        super().__init__()
        self.agent_node = agent_node
        self.tools_support = tools_support
        self.memory = agent_node.memory

    def _run(self, test_type: str, user_id: str = "current_user") -> str:
        """
        Esegue il test tramite ToolSupport che chiama l'Action del Supervisor
        BLOCCA se utente NON registrato
        E AGGIORNA la cache memory.test_svolti con il test completato
        """
        # Validazione tipo test
        valid_tests = ['minicog', 'must', 'mobilita']
        if test_type not in valid_tests:
            return f" Tipo test non valido '{test_type}'. Usa uno tra: {', '.join(valid_tests)}"
        
        #  BLOCCO LIVELLO 1: REGISTRAZIONE OBBLIGATORIA (come KGInterpreter)
        cache = self.memory.get_cached_data("user_info")
        if not cache["registrato"]:
            blocking_message = (
                "️ **UTENTE NON REGISTRATO**\n\n"
                "L'utente non è registrato nella sessione corrente.\n\n"
                "**AZIONI RICHIESTE:**\n"
                "1. Avvertirlo che serve la registrazione\n"
                "2. Chiedergli se vuole registrarsi tramite:\n"
                "   • Pagina web (chiamata al tool: RegisterUserTool)\n"
                "   • Vocalmente (richiamando questo tool: KGInterpreter con input 'Registrazione utente')\n"
            )
            self.agent_node.get_logger().warning(
                f"[ExecuteTestTool]  BLOCCO - Utente NON registrato per test '{test_type}'"
            )
            return blocking_message
        
        #  Utente registrato - Procedi con test
        self.agent_node.get_logger().info(f"[ExecuteTestTool]  Utente registrato - Avvio test '{test_type}'")
        
        # Chiama ToolSupport che gestisce l'Action Client
        result = self.tools_support.execute_test_action(test_type, user_id)
        
        #  AGGIORNAMENTO CACHE TEST COMPLETATI
        if result.get('success'):
            # Recupera lista test_svolti attuale dalla cache
            current_cache = self.memory.get_cached_data("user_info")
            current_tests = current_cache.get("test_svolti", [])
            
            # Aggiungi il test completato (evita duplicati)
            if test_type not in current_tests:
                current_tests.append(test_type)
                #  SALVA nella cache usando il metodo esistente
                self.memory.set_cache_user_info(test_svolti=current_tests)
                self.agent_node.get_logger().info(
                    f"[ExecuteTestTool]  Test '{test_type}' aggiunto a cache.test_svolti: {current_tests}"
                )
            else:
                self.agent_node.get_logger().info(
                    f"[ExecuteTestTool] Test '{test_type}' già presente in cache.test_svolti"
                )

            # Formatta risposta per l'LLM
            test_results = result.get('results', {})
            punteggio_totale = test_results.get('punteggio_totale', '0/N/A')
            stato = test_results.get('stato', 'N/A')

            #  NOTA SPECIALIZZATA PER MUST - RISCHIO + OBESE
            nota_must = ""
            if test_type == "must":
                nota_must = (
                    " **NOTA MUST:** Il test MUST valuta IL RISCHIO di malnutrizione "
                    "(punteggio più alto = maggiore rischio)."
                )
                
                if test_results.get('soggetto_obeso', False):
                    nota_must += (
                        "\n\n **OBESITÀ RILEVATA:** Il soggetto è obeso (BMI >30). "
                        "Anche con MUST basso, richiede attenzione e DIETA SPECIFICA + ATTIVITÀ FISICA."
                    )

            return (
                f" Test '{test_type}' completato con successo!\n"
                f"Punteggio: {punteggio_totale}\n"
                f"Stato: {stato}\n"
                f"Timestamp: {result.get('timestamp', 'N/A')}\n"
                f"{nota_must}\n\n"
                f" **Risultati salvati nel database e cache aggiornata**\n"
                f"Test ora disponibili per query successive."
            )
        else:
            error = result.get('error', 'Errore sconosciuto')
            self.agent_node.get_logger().error(f"[ExecuteTestTool] Errore test '{test_type}': {error}")
            return f" Errore esecuzione test '{test_type}': {error}"

    async def _arun(self, test_type: str, user_id: str = "current_user") -> str:
        return self._run(test_type, user_id)






# ============================================================
# ACTION per Registrazione Utente. 
# in mmodalità web: La gestione avviene tramite il supervisor (pepper_ai_interfaces) tramite pagina web
# in modalità ai: l'llm  farà le domande all'utente chiedendo i dati dovuti e procederà a registrazione e/o correzioni dati
#  correzioni dati possono avvenire a prescindere, quindi anche per utente già registrato che vuole modificare suoi parametri
# ============================================================

class RegisterUserInput(BaseModel):
    modalita: str = "web" # "web" | "ai"
    nome: Optional[str] = None
    cognome: Optional[str] = None
    peso: Optional[float] = None
    altezza: Optional[float] = None
    patologie: Optional[str] = None
    intolleranze: Optional[str] = None


class RegisterUserTool(RobotBaseTool):
    name: str = "RegisterUser"
    description: str = (
        "Nel caso di registrazione tramite 'web'-> Avvia la registrazione utente completa. Mostra il form sul browser, "
        "attendi compilazione, il sistema salva automaticamente tutto nel database e restituisce i dati registrati. "
        "Nel caso di registrazione tramite 'ia'-> Sarai tu a dover chiedere all'utente i dati: Nome, Cognome, Peso, Altezza" \
        "Patologie, e Intolleranze sono esclusivamente le seguenti: PATOLOGIE=['Mal Di Gola', 'Dolori Muscolari'], " \
        "INTOLLERANZE=['Glucosio', 'Lattosio']")
    args_schema: Type[BaseModel] = RegisterUserInput

    metadata: Optional[Dict[str, Any]] = {
        "category": "knowledge",
        "required_tools": [],
        "execution_time": "long",
        "invalidates": ["self"]
    }


    def __init__(self, agent_node, tools_support):
        """
        Args:
            logger: Logger per debug
            agent_node: Agent Node ROS2
            robot_controller: Controllore con call_register_user()
        """
        super().__init__()
        self.logger = agent_node.get_logger()
        self.agent_node = agent_node
        self.tools_support = tools_support
        self.memory=agent_node.memory

    def _run(self, modalita: str = "web", nome=None, cognome=None, peso=None, 
         altezza=None, patologie=None, intolleranze=None) -> str:
        
        #  FIX 1: Inizializza response
        response = None
        
        try:
            #  FIX 2: Validazione modalita PRIMA
            if modalita not in ["web", "ai"]:
                return f" Modalità non valida: '{modalita}'. Usa 'web' o 'ai'"
            
            if modalita == "web":
                response = self.tools_support.call_register_user_action()
            elif modalita == "ai":
                response = self.tools_support.run_ai_user_registration(self.agent_node, nome, cognome, peso, altezza, patologie, intolleranze)
            
            #  Verifica response assegnata
            if response is None:
                self.logger.error("[REGISTER_USER] Response è None")
                return " Servizio registrazione non disponibile"
            
            #  FIX 3: Normalizza response ROS2 → dict Python
            if hasattr(response, 'success'):  # ROS2 Result
                response_dict = {
                    "success": response.success,
                    "nome": getattr(response, 'nome', ''),
                    "cognome": getattr(response, 'cognome', ''),
                    "altezza": getattr(response, 'altezza', ''),
                    "peso": getattr(response, 'peso', ''),
                    "patologie": getattr(response, 'patologie', ''),
                    "intolleranze": getattr(response, 'intolleranze', ''),
                    "timestamp": getattr(response, 'timestamp', '')
                }
            elif isinstance(response, dict):  # Python dict (AI mode)
                response_dict = response
            else:
                self.logger.error(f"[REGISTER] Response tipo sconosciuto: {type(response)}")
                return " Risposta servizio non valida"
            
            #  Usa dict unificato
            if response_dict.get("success"):
                self.memory.set_cache_user_info(
                    nome=response_dict.get("nome", nome),
                    cognome=response_dict.get("cognome", cognome),
                    altezza=response_dict.get("altezza", altezza),
                    peso=response_dict.get("peso", peso),
                    patologie=response_dict.get("patologie", patologie),
                    intolleranze=response_dict.get("intolleranze", intolleranze),
                    registrato=True
                )
                
                return (
                    f" Registrazione {modalita.upper()} OK!\n"
                    f" {response_dict.get('nome', nome) or '?'} {response_dict.get('cognome', cognome) or '?'}\n"
                    f" {response_dict.get('altezza', altezza) or '?'}cm | ️ {response_dict.get('peso', peso) or '?'}kg"
                )
            else:
                return f" {response_dict.get('message', 'Errore sconosciuto')}"
                    
        except Exception as e:
            #  FIX 4: NO exc_info=True per rclpy logger!
            self.logger.error(f"[REGISTER_USER] Errore: {str(e)}")
            return f" Errore: {str(e)}"



    async def _arun(self) -> str:
        """Versione asincrona"""
        return self._run()





# ============================================
# SEZIONE FINALE: FACTORY FUNCTION
# ============================================
def init_robot_tools(agent_node, image_client, memory=None):
    """Crea tutti i tool del robot con il controller condiviso"""
    #global tools_support
    global logger 

    tools_support = agent_node.tools_support #Tools_Support(agent_node, memory)
    logger = logging.getLogger("pepper_ai.tools")

    robot_controller = agent_node.robot_controller
    position_client = agent_node.position_client
    set_joint_client = agent_node.set_joint_client

    # Raccolta dei tool in una lista
    tools = [

    # ===== MOBILITY =====
    MovingTool(agent_node, robot_controller),    #PEr movimenti semplici                 
    WalkingTool(agent_node, robot_controller),   # Per spostamenti verso obiettivi con evitamento ostacoli
    #NavigatingTool(agent_node=agent_node, logger=agent_node.get_logger(), robot_controller=robot_controller),

    # ===== MOTION =====
    SetJointAnglesTool(robot_controller, tools_support),# (comprende anche setHand) Esegue moviemnti giunti con LLM specializzato ricevendo richiesta in linguaggio naturale
    MotionTool(agent_node, robot_controller), # comprende: setState, setPosture, PointObject e playAnimation

    # ===== VISION =====
    #AnalyzeEnvironmentTool(), # (ISTANZIATO SOTTO) Rileva oggetti tramite vlm e ne da descrizione e ne riceve coordinate
    GetImageTool(robot_controller),          
    TrackerTool(agent_node, robot_controller),           # Aggrega: Start/stop tracking, getEmotion e getSubjectCoordinates
    #GetVideoFrameTool(robot_controller),     # Attivabile se lo si desidera    
    #GetCameraCoordinatesTool(robot_controller),     #Purtroppo non funziona bene

    # ===== ROBOT STATE =====
    RobotStateTool(robot_controller),    
    #GetPositionTool(robot_controller),       #GIà integrato dove serve      
    
    # ===== KNOWLEDGE =====
    KgInterpreterTool(agent_node, tools_support), 
    ExecuteTestTool(agent_node, tools_support),                 
    RegisterUserTool(agent_node, tools_support),

]
    #  inizializza Planner con la lista completa
    #initialize_planner(agent_node=agent_node, available_tools=tools)

    #  PlannerTool e AnalyzeEnvironmentTool ALL'INIZIO con maggiore priorità nella lista del planner
    #tools.insert(0, PlannerTool(agent_node=agent_node))
    tools.insert(1, AnalyzeEnvironmentTool(
        agent_node=agent_node, 
        image_client=agent_node.image_client, 
        position_client=agent_node.position_client, 
        set_joint_client=agent_node.set_joint_client,
        mock_mode=getattr(agent_node, 'mock_mode', False) # Usa modalità mock se specificato nell'agent_node.
    ))

    return tools  #  RITORNA la lista completa (l'agent li riceve nell'init)






# Qui a seguire i tool in disuso per vari motivi:




'''
# Topic Video Frame
# Input schema per il tool: GetVideoFrame
class GetVideoFrameInput(BaseModel):
    pass  # Nessun parametro richiesto


# Tool che wrappa il topic Video
class GetVideoFrameTool(RobotBaseTool):
    name: str = "GetVideoFrame"
    description: str = "Verifica se un frame video è disponibile dalla camera del robot"
    args_schema: Type[BaseModel] = GetVideoFrameInput

    metadata: Optional[Dict[str, Any]] = {
        "category": "vision",
        "required_tools": [],
        "execution_time": "long",
        "invalidates": ["self"]
    }


    def __init__(self, robot_controller):
        super().__init__()
        self.robot_controller = robot_controller

    def _run(self) -> str:
        # Ottiene l'ultimo frame video
        frame = self.robot_controller.get_latest_video_frame()
        if frame is None:
            return "Nessun frame video disponibile. La camera potrebbe non essere attiva."

        # Ottieni informazioni sul frame
        height, width, channels = frame.shape
        return f"Frame video disponibile - Dimensioni: {width}x{height}, Canali: {channels}"

        


        
# Servizio GetPosition
# Input schema per il tool: GetPosition
class GetPositionInput(BaseModel):
    pass


class GetPositionTool(RobotBaseTool):
    name: str = "GetPosition"
    description: str = "Ottiene la posizione attuale del robot in coordinate x, y e orientamento theta"
    args_schema: Type[BaseModel] = GetPositionInput

    metadata: Optional[Dict[str, Any]] = {
        "category": "robot_state",
        "required_tools": [],
        "execution_time": "short",
        "invalidates": ["self"]
    }



    def __init__(self, robot_controller):
        super().__init__()
        self.robot_controller = robot_controller

    def _run(self) -> str:
        response = self.robot_controller.call_get_position()
        if response is None:
            return "Errore: nessuna risposta dal servizio get_position"
        return f"Posizione: x={response.x}, y={response.y}, theta={response.theta}"



#Commentato per non confonedere l'LLM: adesso viene utilizzato Walking ossia MovingTo+ObstacleAvoidance
# ACTION: Navigating

class NavigatingInput(BaseModel):
    target_x: float = Field(description="Coordinata X di destinazione (metri)")
    target_y: float = Field(description="Coordinata Y di destinazione (metri)")

class NavigatingTool(RobotBaseTool):
    name: str = "Navigating"
    description: str = "Naviga il robot verso coordinate specifiche"
    args_schema: Type[BaseModel] = NavigatingInput

    def __init__(self, agent_node, logger, robot_controller: RobotController):
        super().__init__()
        self.agent_node = agent_node
        self.robot_controller = robot_controller
        
        # CENTRALIZED LOGGER PER TOOL - prefisso univoco "NAVIGATING"
        self.logger = logger
        
        self.logger.info(" NavigatingTool inizializzato")

    def _run(self, target_x: float, target_y: float, use_map: bool = False, map_name: str = "") -> str:
        """Esecuzione sincrona della navigazione"""
        self.logger.info(
            f" Avvio navigazione verso ({target_x:.2f}, {target_y:.2f}), use_map={use_map}"
        )
        
        try:
            # Log posizione attuale prima della navigazione
            robot_pose = self.robot_controller.call_get_position()
            if robot_pose:
                self.logger.debug(
                    f" Posizione attuale: x={robot_pose.x:.2f}, y={robot_pose.y:.2f}"
                )
            
            # Esegue navigazione
            result = self.robot_controller.send_navigating_action(
                target_x=target_x,
                target_y=target_y,
                use_map=use_map,
                map_name=map_name
            )
            
            if result is None:
                self.logger.error(" Navigazione fallita: nessun risultato ricevuto")
                return " Errore: Navigazione fallita - action server non disponibile"
            
            if result.success:
                self.logger.info(f" Navigazione completata con successo!")
                return f" Navigazione verso ({target_x:.2f}, {target_y:.2f}) completata"
            else:
                self.logger.warn(f"️ Navigazione interrotta: {result.message}")
                return f"️ Navigazione interrotta: {result.message}"
        
        except Exception as e:
            self.logger.error(f" Errore critico navigazione: {str(e)}")
            return f" Errore critico: {str(e)}"

    async def _arun(self, target_x: float, target_y: float, use_map: bool = False, map_name: str = "") -> str:
        """Esecuzione asincrona (compatibilità LangChain)"""
        self.logger.debug(" _arun chiamata (delegata a _run)")
        return self._run(target_x, target_y, use_map, map_name)

        
# Action Browsing
# Input schema per il tool: Browsing (momentaneamente disabilitato per l'LLM perché le pagine necessarie le mostra il supervisor)

class BrowsingInput(BaseModel):
    html_page: str = Field(
        ..., 
        description="Nome della pagina HTML da caricare (es. 'registrazione.html', 'login.html')"
    )
    use_tablet: bool = Field(
        default=False,
        description="Se True, carica la pagina sul tablet Pepper; se False, su browser locale (mock mode)"
    )
    wait_for_data: bool = Field(
        default=True, #Valore non più usato, lasciato per legacy
        description="Se True, attende il completamento del form prima di ritornare; se False, ritorna subito con URL"
    )
    timeout: float = Field(
        default=30.0, #Valore non più usato, lasciato per legacy
        description="Timeout in secondi per aspettare i dati del form (default: 30.0)"
    )



class BrowsingTool(RobotBaseTool):
    name: str = "Browsing"
    description: str = (
        "Carica una pagina HTML sul tablet Pepper o nel browser locale (modalità mock).\n"
        "Può aspettare il completamento di un form prima di ritornare i dati.\n"
        "Utilizzo:\n"
        "- login.html: Form di login\n"
        "- attivo.html: Schermata di stato attivo\n"
        "- vuoi_effettuare_il_test.html: Richiesta conferma test\n"
        "- minicog_orologio_parte1.html: Test cognitivo - imposta orologio\n"
        "- minicog_orologio_parte2.html: Test cognitivo - disegno orologio\n"
        "- minicog_parole.html: Test cognitivo - memorizzazione parole\n"
        "- minicog_parole_verifica.html: Test cognitivo - verifica parole\n"
        "- test_emoji.html: Test emoji\n"
        "- thinking.html: Schermata di attesa\n"
        "- dati_must.html: Visualizzazione parametri vitali\n"
        "- si_no.html: Domanda sì/no\n"
        "- disattivo.html: Schermata di stato inattivo\n"
        "- autoValutazione_3_opzioni.html: Auto-valutazione con 3 opzioni\n"
        "- autoValutazione_5_opzioni.html: Auto-valutazione con 5 opzioni"
    )
    args_schema: Type[BaseModel] = BrowsingInput

    def __init__(self, robot_controller):
        super().__init__()
        self.robot_controller = robot_controller

    def _run(
        self, 
        html_page: str, 
        use_tablet: bool = False, 
        wait_for_data: bool = True, 
        timeout: float = 30.0
    ) -> str:
        """
        Esegue il caricamento della pagina e raccolta dati
        """
        try:
            result = self.robot_controller.send_browsing_action(
                html_page=html_page,
                use_tablet=use_tablet,
                wait_for_data=wait_for_data,
                timeout=timeout
            )
            
            if not result or not result.get("success", False):
                return f"Errore nel caricamento della pagina '{html_page}'. Timeout o errore del server."
            
            # Se non attendi dati, ritorna solo URL
            if not wait_for_data:
                return (
                    f"Pagina '{html_page}' caricata correttamente.\n"
                    f"URL: {result.get('page_url', 'N/A')}\n"
                    f"(In attesa di interazione dell'utente)"
                )
            
            # Se attendi dati, parsa e ritorna il risultato
            try:
                import json
                form_data = json.loads(result.get("form_data_json", "{}"))
                
                # Rimuovi page_url dai dati se presente
                form_data.pop("page_url", None)
                
                if not form_data:
                    return (
                        f"Pagina '{html_page}' elaborata.\n"
                        f"Nessun dato di form raccolto."
                    )
                
                # Formatta i dati per output leggibile
                data_str = "\n".join([f"  - {k}: {v}" for k, v in form_data.items()])
                
                return (
                    f"Pagina '{html_page}' completata con successo.\n"
                    f"Dati raccolti:\n{data_str}"
                )
            
            except Exception as e:
                return (
                    f"Pagina '{html_page}' caricata.\n"
                    f"Errore parsing dati: {str(e)}"
                )
        
        except Exception as e:
            return f"Errore durante l'esecuzione: {str(e)}"
'''
