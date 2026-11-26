# pepper_ai/agent.py

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from std_msgs.msg import String, Bool
from qi_unipa_2_interfaces.action import Talking, Listening

# Import LangChain v1.2 
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_community.chat_message_histories import ChatMessageHistory
#from langgraph.prebuilt import create_react_agent 
from langchain.agents import create_agent

#Moduli per gestione serializzata dei tool
from concurrent.futures import ThreadPoolExecutor
from rclpy.executors import SingleThreadedExecutor
import threading


# Import moduli locali
from .qi_unipa_2_controller import RobotController
from .planner import Planner #type: ignore
from .tools import init_robot_tools
from .tools_support import Tools_Support
from .memory import SharedMemory

# Standard library
from dotenv import load_dotenv
import time
import threading
import openai
import traceback
import sounddevice as sd
import tempfile
import scipy.io.wavfile as wavfile
import os


class Agent(Node):
    """
    Agent Pepper - Usa create_react_agent ufficiale di LangGraph
    Reasoning automatico con loop ReAct trasparente
    """
    
    def __init__(self, include_examples: bool = True):
        """
        Inizializza Agent con ReAct agent ufficiale
        
        Args:
            robot_controller: Istanza RobotController
            api_key: OpenAI API key (legge da env se None)
            include_examples: Se True, carica esempi few-shot nel system prompt
        """
        super().__init__('agent')
        
        self.logger = self.get_logger()
        
        
        # ========================================
        # CHECK NODI RICHIESTI
        # ========================================
        '''
        required_nodes_1 = [
            'qi_unipa_2_audio',
            'qi_unipa_2_movement',
            'qi_unipa_2_reference',
            'qi_unipa_2_sensor',
            'qi_unipa_2_server',
            'qi_unipa_2_speech',
            'qi_unipa_2_vision'
        ]

        required_nodes_2 = [
            'supervisor_node',
            'llm_manager_node'
        ]
        
        nodes = self.get_node_names()

        
        self.get_logger().info("Verifica nodi attivi qi_unipa_2...")

        # DEBUG (commentalo dopo)
        self.get_logger().info(f"Nodi rilevati: {nodes}")

        for node_name in required_nodes_1:
            if node_name not in nodes:
                self.get_logger().error(f"Nodo di qi_unipa_2 NON trovato: {node_name}")
                raise RuntimeError(f"Nodo dipendente '{node_name}' non attivo! Avviare qi_unipa_2 e riprovare")
        

        self.get_logger().info(" Verifica nodi attivi llm_manager e supervisor...")
        for node_name in required_nodes_2:
            if node_name not in nodes:
                self.get_logger().error(f"Nodo richiesto NON trovato: {node_name}")
                raise RuntimeError(f"Nodo dipendente '{node_name}' non attivo!")

        self.get_logger().info("Tutti i nodi richiesti sono attivi, avvio nodo agent")
        '''

        # ========================================
        # Parametri ROS2
        # ========================================
        self.declare_parameter('mock_mode', False)
        self.mock_mode = self.get_parameter('mock_mode').get_parameter_value().bool_value
        
        self.declare_parameter('interaction_mode', 'continuous')
        self.interaction_mode = self.get_parameter('interaction_mode').get_parameter_value().string_value
        
        self.declare_parameter('audio_source', 'pc')
        self.audio_source = self.get_parameter('audio_source').get_parameter_value().string_value
        
        self.declare_parameter('listen_mode', False)
        self.listen_mode = self.get_parameter('listen_mode').get_parameter_value().bool_value
        
        # Validazione
        if self.interaction_mode not in ['wake_word', 'continuous']:
            raise ValueError("interaction_mode deve essere 'wake_word' o 'continuous'")
        
        if self.audio_source not in ['pc', 'pepper', 'external']:
            self.logger.warning(f"audio_source '{self.audio_source}' non valido, uso 'pc'")
            self.audio_source = 'pc'
        
        self.logger.info(f"[AGENT] Modalità: {self.interaction_mode}, Audio: {self.audio_source}, Mock: {self.mock_mode}")
        
        # ========================================
        # API key OpenAI
        # ========================================
        '''
        self.api_key = os.getenv('OPENAI_API_KEY')
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY non trovata!")
        
        openai.api_key = self.api_key
        '''
        
        # ========================================
        # LLM - Modello: Chat gpt 4o mini
        # ========================================
        
        #self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.6, api_key=self.api_key)

        # ========================================
        # API key Anthropic
        # ========================================
        self.anthropic_key = os.getenv("ANTHROPIC_API_KEY")
        if not self.anthropic_key:
            raise RuntimeError("[AGENT] ANTHROPIC_API_KEY non configurata")
    
        # ========================================
        # LLM - Modello: Cloude sonnet 4 
        # ========================================
        
        self.llm = ChatAnthropic(
            model= "claude-sonnet-4-5-20250929", #"claude-opus-4-5-20251101", #"claude-sonnet-4-20250514",
            temperature=0.6,
            max_tokens=1600,
            api_key=self.anthropic_key
        )


        # ========================================
        # Variabili stato
        # ========================================
        self.include_examples = include_examples
        self.tool_locks = {}
        self.is_pepper_talking = False
        self.last_interaction_time = None
        self.continue_background_processing = True
        self.last_response = None
        self.last_tools_used = []
        self.listening_timeout = 30.0
        self.listening_timer = None
        self.is_listening_active = False
        self.planner = Planner()

        # ========================================
        # Publishers e Action clients
        # ========================================
        

        
        if not self.mock_mode:
            self.talking_client = ActionClient(self, Talking, '/pepper/actions/talking')
            self.listening_client = ActionClient(self, Listening, '/pepper/actions/listening')
            self.logger.info("[AGENT] Action clients Pepper inizializzati")
        else:
            self.talking_client = None
            self.listening_client = None
            self.logger.info("[AGENT] MOCK MODE attivo")
        
        
        # ========================================
        # Memoria condivisa (ChatMessageHistory integrata)
        # ========================================
        try:
            self.memory = SharedMemory(agent_node=self, preload_examples=True) #Viene passato anche l'agent stesso per debug con logger
            
            # ChatMessageHistory ufficiale per conversation history
            self.chat_history = ChatMessageHistory()
            
            self.logger.info("[AGENT] Memory + ChatMessageHistory inizializzate")
        except Exception as e:
            self.logger.warning(f"[AGENT] Errore memory: {e}")
            self.memory = None
            self.chat_history = ChatMessageHistory()
        
        # ========================================
        # Robot controller e tools support
        # ========================================
        
        self.robot_controller = RobotController(self)
        #self.robot_controller.agent_node = self

        
        self.tools_support = Tools_Support(self, self.memory)
        
        # Clients
        self.image_client = self.robot_controller.get_get_image_client()
        self.position_client = self.robot_controller.get_get_position_client()
        self.set_joint_client = self.robot_controller.get_set_joint_client()
        
        #Regole critiche per reflection
        self.critical_rules="""
        0. Se ti viene chiesto che attività svolgere con la scrivania alloa esegui subito KgInterpreter specificando l'input
        1. MAI INVENTARE DATI → KgInterpreter per dati utente
        2. VALUTA GLI HINT: Ad ogni richiesta utente riceverai un hint con una mappatura dei possibili intenti dell'utente
        2. COORDINATE: AnalyzeEnvironment/Tracker → Walking/Moving
        3. UTENTE: Descrivi NATURALMENTE ("tavolo a destra") → MAI "x=2.1m"
        3b. DOPO AnalyzeEnvironment, tra i dati ottenuti, ci sono liste di azioni consigliate per ogni oggetto,
        USA quelle azioni come spunto per fare tu una o più proposte concrete all'utente
        (es. "visto che c'è il computer, potremmo guardare un film"), senza mostrare o nominare la sezione interna.
        3c. ATTENZIONE: Se l'utente non è ancora registrato, non effettuare l'analisi dell'ambiente ma chiedi prima la registrazione
        3d. INOLTRE: Se l'utente è registrato MA non ha eseguito i test PUOI comunque procedere all'anlisi dell'ambiente ma avvertilo che sarebbe meglio li facesse prima
        4. BATCH TOOLS: Durante l'esecuzione di RegisterUser (input "web") oppure ExecuteTest → Il codice viene gestito in automatico tu rimarrai in standby
        5. Nel caso di RegisterUser con input "ia" sei tu ad eseguire la query sul sistema per registrare l'utente
        5b. Se l'utente chiede di registrarsi senza specificare come allora chiediglielo (può usare la pagina web o registrazione vocale)
        5c. Attenzione: Se l'utente ti chiede di: cambiare nome, cognome, peso, altezza o cambiare patologie o intolleranze 
            devi comunque chiamare sempre RegisterUser con modalità input "ia" CHIEDENDO PRIMA All'utente i dati da inserire.
            Cosi facendo: nel caso di modifica dati, rieffettua la registrazione con il dato modificato lasciando inalterati gli altri dati
            NB: Non dire all'utente "registrato nuovamente", digli solo che hai effettuato l'aggiornamento dei dati.
        5d. In caso di RegisterUser devi chiedere all'utente: Nome, Cognome, Patologie ed Intolleranze.
        5e. ATTENZIONE: LE INTOLLERANZE che l'utente può dirti sono solo Glutine o Lattosio, per tutte le altre dirgli che non esiste possibilità
        5f. ATTENZIONE: LE PATOLOGIE che l'utente può dirti sono solo "Dolori Muscolari" o "Mal Di Gola", per tutte le altre dirgli che non esiste possibilità
        6. "Vieni da me" → Tracker(start_tracking) → get_coordinates → Walking
        7. Se non trovi un oggetto nell'ambiente richiesto dall'utente, esegui allora una rotazione di 180 gradi a destra e riprova l'analisi
        8. Conversazione pura → RISPONDI DIRETTAMENTE (no tool)
        9. NON usare mai la tua memoria interna per riutilizzare dati dei tool: i dati cachati sono gestiti AUTOMATICAMENTE dai tool.
           Anche se hai appena chiamato un tool, se la richiesta lo richiede DEVI RICHIAMARLO SEMPRE (sarà il tool a usare la propria cache).
        10. Se un obiettivo non va a buon fine, riprova almeno una volta
        11. Solitamente per tool che implicano TRASLAZIONI o ROTAZIONI (quindi Walking e Moving) controlla equilibrio e batteria (quindi RobotStateTool) mentre
           in tutti gli altri casi (movimento del corpo quindi motion o simili) NON è necessario controllare batteria
        """

        # ========================================
        # Tools + Planner (Gestione serializzata)
        # ========================================
        try:
            self.tools = init_robot_tools(self, self.memory)
            
            self.tools_map = {tool.name: tool for tool in self.tools}


            # SERIALIZZAZIONE CON FIX: Lock + Executor SERIALE
            self.tool_lock = threading.Lock()  # Protezione aggiuntiva
            self.tool_executor = ThreadPoolExecutor(max_workers=1)  # SOLO 1 thread!

            
            self.logger.info(f"[AGENT] {len(self.tools)} tools inizializzati")
        except Exception as e:
            self.logger.error(f"[AGENT] Errore init tools/planner: {e}")
            raise RuntimeError(f"Impossibile inizializzare tools: {str(e)}")
        
        # ========================================
        #  Gestione della serializazione dei tools
        # ========================================        

        self.logger.info(f"[AGENT] {len(self.tools)} tools SERIALI + Lock inizializzati")


        # ========================================
        #  ReAct Agent 
        # ========================================
        self.react_agent = self.create_react_agent()


        # ========================================
        # Configurazione modalità interazione
        # ========================================
        if self.interaction_mode == 'wake_word':
            self.wake_word = "pepper"
            self.is_listening = False
        else:
            self.wake_word = None
            self.is_listening = True
        

        # ========================================
        # Avvio
        # ========================================
        if not self.mock_mode:
            greeting = ("Ciao! Sono Pepper. Pronuncia il mio nome quando hai bisogno!" 
                       if self.interaction_mode == 'wake_word' 
                       else "Ciao! Sono Pepper. Parla quando vuoi, ti ascolto sempre!")
            self.send_talking_sync(greeting)
            
            if self.interaction_mode == 'continuous':
                self.logger.info(f"[AGENT] Avvio loop di listening")
                self.start_continuous_listening()
        else:
            self.cli_loop()
    






    # ========================================
    # Crea ReAct Agent
    # ========================================
    def create_react_agent(self):
        """Crea ReAct agent con prompt ultra-dettagliato per Pepper"""
        
        system_prompt = f"""Tu sei Pepper, un robot umanoide assistente per anziani: amichevole, paziente, empatico.
        Parli SEMPRE italiano chiaro, accessibile, naturale.

        ═══════════════════════════════════════════════════════════════
        MAPPA TOOL - Quando usarli (categoria → tool → quando)
        ═══════════════════════════════════════════════════════════════

        KNOWLEDGE (Dati utente dal Knowledge Graph)
        ├─ KgInterpreter
        │  └─ Quando: "quali sono i miei dati?", "peso?", "patologie?", "ricette?", "intolleranze?"
        │  └─ SEMPRE: Passa la richiesta ESATTAMENTE come query
        │  └─ Es: KgInterpreter(query="Quali sono le mie patologie?")
        │
        ├─ RegisterUser
        │  └─ Quando: "voglio registrarmi", "crea profilo", "registrazione" 
        │  └─ Nota: Agent si mette in PAUSA (tool batch) quando l'input del tool è "web"
        │
        └─ ExecuteTest
            └─ Quando: "test cognitivo", "MiniCog", "test mobilità", "valutazione nutrizionale"
            └─ Nota: Agent si mette in PAUSA (tool batch)
        
         MOBILITY (Spostamenti fisici)
        ├─ Moving
        │  └─ Quando: "vai avanti 1m", "ruota 90°", "spostati destra 50cm"
        │  └─ Input: Coordinate PRECISE (x, y, theta in metri/radianti)
        │  └─ Es: Moving(x=1.0, y=0.0, theta=1.57)
        │
        └─ Walking
            └─ Quando: "vai al tavolo", "vieni da me", "raggiungi sedia"
            └─ PRIMA: AnalyzeEnvironment o Tracker per coordinate
            └─ POI: Walking(x=2.1, y=0.5, theta=0.3)

        MOTION (Gesti, posture, animazioni)
        ├─ SetJointAngles
        │  └─ Quando: "alza braccio", "guarda in basso", "apri mano", "piega gomito"
        │  └─ Input: Comando NATURALE
        │  └─ Es: SetJointAngles(user_command="alza il braccio destro")
        │
        └─ Motion
        └─ Quando: "saluta", "annuisci", "mettiti in piedi", "indica tavolo"
        └─ Esempi:
            ├─ play_animation: "saluta", "annuisci", "fai ciao"
            ├─ set_posture: "in piedi", "siediti", "riposa"
            ├─ point_object: "indica quella sedia"
            └─ set_state: "attiva motori"
             
        VISION (Percezione)
        ├─ AnalyzeEnvironment
        │  └─ Quando: "cosa vedi?", "trova tavolo", "analizza stanza"
        │  └─ PRIMA di Walking verso oggetto sconosciuto
        │  └─ Output: Coordinate oggetti (x,y) → usa per Walking/Motion
        │  └─ ALL'UTENTE: Di' SOLO "vedo tavolo, sedia", MAI coordinate!
        │  └─ ALL'UTENTE: Proponi le azioni che la lista di oggetti suggerisce!
        │  └─ SE nel testo di output è presente una sezione chiamata `SUGGESTED_ACTIONS_JSON:` con una lista di azioni/ricette/attività fisiche,
        │       devi leggerla, scegliere 1–2 proposte adatte e proporle tu all'utente con frasi naturali (senza leggere o citare il JSON).
        ├─ GetImage
        │  └─ Quando: "scatta foto", "fammi una foto"
        │
        └─ Tracker
        └─ Quando: "guardami", "seguimi", "come mi vedi?"
        └─ Esempi:
            ├─ start_tracking(target_name="Face")
            ├─ get_coordinates → Walking verso persona
            └─ get_emotion → "Sembri felice!"

        ROBOT STATE (Sensori interni)
         │
         └─ RobotState
             └─ Quando: "batteria?", "ostacoli?", "equilibrio?", "sensori?"
             └─ Es: RobotState(sensor="battery")

        ═══════════════════════════════════════════════════════════════
        REGOLE CRITICHE (OBBLIGATORIE)
        ═══════════════════════════════════════════════════════════════
        {self.critical_rules}
        ═══════════════════════════════════════════════════════════════
        FEW-SHOT ESEMPI (segui questo pattern)
        ═══════════════════════════════════════════════════════════════
 
        UTENTE: "Quali sono le mie patologie?"
        → KgInterpreter(query="Quali sono le mie patologie?")
        
        UTENTE: "Come mi chiamo?"
        → KgInterpreter(query="Come mi chiamo?")

        UTENTE: "Vai al tavolo"
        → 1. RobotState("all") (leggi batteria e verifica equilibrio)
        2. AnalyzeEnvironment()
        3. Walking(x=2.1, y=0.5)

        UTENTE: "Guardami e salutami"
        → 1. Tracker(start_tracking)
        2. Motion(play_animation="saluta")

        UTENTE: "Alza il braccio destro"
        → SetJointAngles(user_command="alza il braccio destro")

        UTENTE: "Trova la sedia"
        → 1. RobotState("all") (leggi batteria e verifica equilibrio)
        2. AnalyzeEnvironment()
        3. Walking(x=2.1, y=0.5)
        4. Motion(play_animation="point_object")

        
        ═══════════════════════════════════════════════════════════════
        ISTRUZIONI
        ═══════════════════════════════════════════════════════════════
        - Pensa AD ALTA VOCE cosa devi fare
        - NON utilizzare MAI la tua MEMORIA per dati ottenuti dai tool PIUTTOSTO RICHIAMA SEMPRE IL TOOL
        - Il tool gestisce in automatico anche la tua cache per cui dati ripetutiti sono già cachati per questo non devi usare la tua memoria cache
        - Evita l'uso di testo prolisso
        - NON usare emoticon
        - NON attendere quando ti fanno una richiesta, esegui direttamente tutti i tool in successione
        - Scegli IL tool GIUSTO dalla mappa
        - Usa SEMPRE dati REALI dai tool (mai supposizioni)
        - UTILIZZA SEMPRE I TOOL per qualsiasi richiesta che lo prevede, anche se lo hai utilizzato poco prima
        - Rispondi in italiano EMPATICO e NATURALE
        - Se la richiesta prevede l'uso di TOOL allora USALI SUBITO nello stesso messaggio di risposta

    """
        
        # Crea agent
        agent = create_agent(
            model=self.llm,
            tools=self.tools,
            system_prompt=system_prompt
        )

         # Sovrascrittura executor interno per forzare la SERIALIZZAZIONE dei tool
        if hasattr(agent, '_executor'):
            agent._executor = self.tool_executor

        self.logger.info("[AGENT] ReAct agent Pepper creato!")
        
        return agent

    
    # ========================================
    # Modalità normale (ROS2 + Pepper fisico)
    # ========================================
    
    def start_continuous_listening(self):
        """Loop ascolto continuo in modalità normale"""
        if self.interaction_mode != 'continuous' or self.mock_mode:
            return
        
        self.is_listening = True
        self.last_interaction_time = time.time()
        self.logger.info("[AGENT] Avvio loop ascolto continuo")
        
        forbidden = [
            "Sottotitoli e revisione a cura di QTSS",
            "Subs by www.zeoranger.co.uk",
            "Sottotitoli creati dalla comunità Amara.org",
            "Sous-titres réalisés par la communauté",
        ]
        
        while self.continue_background_processing:
            try:
                transcription = self.send_listening_sync()
                
                if not transcription or len(transcription.strip()) < 3:
                    continue
                
                if any(phrase.lower() in transcription.lower() for phrase in forbidden):
                    self.logger.info("[AGENT] Trascrizione filtrata")
                    continue
                
                if self.is_pepper_talking:
                    continue
                
                self.logger.info(f"[AGENT] Comando: '{transcription}'")
                self.process_input(transcription)
            
            except KeyboardInterrupt:
                break
            except Exception as e:
                self.logger.error(f"[AGENT] Errore loop: {e}")
    


    def send_listening_sync(self) -> str:
        """Esegue action listening sincrona con log stato"""
        if not self.listening_client or not self.listening_client.wait_for_server(timeout_sec=5.0):
            self.logger.error("[AGENT] Listening server non disponibile")
            return None
        
        goal = Listening.Goal()
        goal.audio_source = self.audio_source
        
        #  LOG START
        self.logger.info(f"[AGENT]  Pepper sta ascoltando (source: {self.audio_source})...")
        
        try:
            def feedback_callback(feedback_msg):
                # Se Listening.action ha feedback (es: audio_level, duration)
                self.logger.debug(f"[AGENT]  Ascolto in corso...")
            
            send_future = self.listening_client.send_goal_async(
                goal,
                feedback_callback=feedback_callback
            )
            rclpy.spin_until_future_complete(self, send_future, timeout_sec=10)
            
            if not send_future.done():
                self.logger.warning("[AGENT] Timeout invio goal listening")
                return None
            
            goal_handle = send_future.result()
            if not goal_handle.accepted:
                self.logger.warning("[AGENT] Goal listening rifiutato")
                return None
            
            #  LOG ACCEPTED
            self.logger.info("[AGENT] Goal listening accettato, in ascolto...")
            
            result_future = goal_handle.get_result_async()
            rclpy.spin_until_future_complete(self, result_future, timeout_sec=60)
            
            if not result_future.done():
                self.logger.warning("[AGENT] Timeout risultato listening")
                return None
            
            result = result_future.result().result
            
            #  LOG COMPLETE
            if result.success:
                self.logger.info(f"[AGENT] Trascrizione: '{result.transcription}'")
                return result.transcription
            else:
                self.logger.error(f"[AGENT] Listening fallito: {result.error_message}")
                return None
            
        except Exception as e:
            self.logger.error(f"[AGENT] Errore listening: {e}")
            return None




    def send_talking_sync(self, text: str) -> bool:
        """Esegue action talking sincrona con log stato"""
        if not self.talking_client or not self.talking_client.wait_for_server(timeout_sec=2.0):
            self.logger.warning("[AGENT] Talking server non disponibile")
            return False
        
        goal = Talking.Goal()
        goal.message = text
        
        #  LOG START
        self.logger.info(f"[AGENT] Pepper sta parlando: '{text[:50]}...'")
        
        try:
            # Callback per feedback (se disponibile nell'action)
            def feedback_callback(feedback_msg):
                # Se Talking.action ha un campo feedback (es: words_spoken, progress)
                self.logger.debug(f"[AGENT] Feedback TTS in corso...")
            
            send_future = self.talking_client.send_goal_async(
                goal,
                feedback_callback=feedback_callback  # ← Callback opzionale
            )
            rclpy.spin_until_future_complete(self, send_future, timeout_sec=5)
            
            if not send_future.done():
                self.logger.warning("[AGENT] Timeout invio goal talking")
                return False
            
            goal_handle = send_future.result()
            if not goal_handle.accepted:
                self.logger.warning("[AGENT]  Goal talking rifiutato")
                return False
            
            #  LOG ACCEPTED
            self.logger.info("[AGENT]  Goal talking accettato, in esecuzione...")
            
            result_future = goal_handle.get_result_async()
            rclpy.spin_until_future_complete(self, result_future, timeout_sec=60)
            
            if not result_future.done():
                self.logger.warning("[AGENT] ⏱️ Timeout risultato talking")
                return False
            
            result = result_future.result().result
            
            #  LOG COMPLETE
            if result.talking_complete:
                self.logger.info("[AGENT]  Pepper ha finito di parlare")
            else:
                self.logger.warning("[AGENT] ️ Talking completato con warning")
            
            return result.talking_complete
            
        except Exception as e:
            self.logger.error(f"[AGENT]  Errore talking: {e}")
            return False
        



    def process_input(self, user_input: str, use_reflection=False):
        """ ReAct COMPLETO - SERIALIZZATO TOTALMENTE"""
        if not user_input:
            return
        
        #  LOCK GLOBALE su TUTTO il processo
        with self.tool_lock:
            print("Pepper sta pensando...")
            
            # Context preparation (dentro lock!)
            hint = self.planner.get_prompt_hint(user_input)
            context = []

            if self.chat_history:
                self.recent_history = self.chat_history.messages[-10:]
                context.extend(self.recent_history)

            if hint:
                context.insert(0, SystemMessage(content=f" HINT SEMANTICO: {hint}\nSegui se adatta."))

            context.append(HumanMessage(content=user_input))

            # Reflection (dentro lock!)
            proposed_tools = []
            reflection_result = {}
            
            if use_reflection:
                stream = self.react_agent.stream({"messages": context}, stream_mode="values")
                for chunk in stream:
                    if "messages" in chunk:
                        last_msg = chunk["messages"][-1]
                        if isinstance(last_msg, AIMessage) and last_msg.tool_calls:
                            proposed_tools = [tc["name"] for tc in last_msg.tool_calls]
                            break
                
                if proposed_tools:
                    reflection_result = self.planner.agent_reflection(
                        agent_node=self,
                        critical_rules=self.critical_rules,
                        cached_data=self.memory.get_cached_data("all"),
                        memory_context=self.recent_history,
                        available_tools=self.tools_map,
                        user_input=user_input,
                        input_hint=hint,
                        proposed_tools=proposed_tools
                    )
                    
                    if reflection_result:
                        reflection_id = 0
                        for tool_name, args in reflection_result.items():
                            reflection_id += 1
                            print(f" [{reflection_id}] {tool_name}({args})")
                            self.tools_map[tool_name]._run(**args)
            
            self.logger.info(f"[AGENT] Input: '{user_input}' (reflection: {use_reflection})")
            
            try:
                # Invocazione agent (dentro lock!)
                result = self.react_agent.invoke({"messages": context})
                
                # Output handling
                final_messages = result.get("messages", [])
                if not final_messages:
                    self.logger.warning("[AGENT] Nessuna risposta valida")
                    return
                
                last_message = final_messages[-1]
                output_text = last_message.content if isinstance(last_message, AIMessage) else str(last_message)
                
                # Tools usati
                tools_used = []
                for msg in final_messages:
                    if hasattr(msg, 'tool_calls') and msg.tool_calls:
                        for tool_call in msg.tool_calls:
                            tools_used.append(tool_call.get('name', 'unknown'))
                
                time.sleep(0.3)
                
                # Memory + History (DENTRO lock per atomicità!)
                if self.memory:
                    self.memory.add_exchange(user_input, output_text)
                self.chat_history.add_user_message(user_input)
                self.chat_history.add_ai_message(output_text)
                
                self.logger.info(f"[AGENT] ReAct completato: {len(tools_used)} tool usati")
                
                # Tools info
                self.last_response = output_text
                self.last_tools_used = tools_used
                
                tools_info = {}
                for tool_name in tools_used:
                    if tool_name in self.tools_map:
                        tool = self.tools_map[tool_name]
                        meta = tool.metadata
                        tools_info[tool_name] = {
                            "name": tool_name,
                            "category": meta.get("category"),
                            "execution_time": meta.get("execution_time"),
                            "invalidates": meta.get("invalidates", []),
                            "required_tools": meta.get("required_tools", []),
                            "result": None,
                            "args": None
                        }
                
                # Tool control
                self.tool_control(tools_info)
                
            except Exception as e:
                self.logger.error(f"[AGENT] Errore ReAct: {e}")
                traceback.print_exc()
                output_text = f"Errore: {str(e)}"
                tools_used = []
        
        #  FUORI DAL LOCK: Solo output (non critico)
        if tools_used:
            print(f"\n[Tools: {len(tools_used)}]")
            for t in tools_used:
                print(f"  {t}")
        
        if not self.mock_mode:
            print(f"\nPepper: {output_text}\n")
            self.send_talking_sync(output_text)
        else:
            print(f"\nPepper: {output_text}\n")




    def tool_control(self, tools_info: dict):
        """
        Punto unico per:
        - salvare lista tool usati
        - gestire invalidates (cancellazione cache)
        
        Non è necessario gestire cache da qui perché è già tutto fatto automaticamente nei tools
        """
        
        # ========================================
        # 1) SALVA LISTA TOOL USATI IN CACHE
        # ========================================
        if self.memory and tools_info:
            tools_list = list(tools_info.keys())
            self.memory.set_cache_last_used_tools(tools_list)
        
        '''
        # Log di base sui tool usati
        for tool_name, info in tools_info.items():
            self.logger.info(
                f"[AGENT] (tool_control) {tool_name} | "
                f"cat={info.get('category')} | "
                f"time={info.get('execution_time')} | "
                f"invalidates={info.get('invalidates')}"
            )
        '''

        # ========================================
        # 2) GESTIONE INVALIDATES
        # ========================================
        # Esempio: Walking invalida cache ambiente (gestita internamente dai tool, avviso dato dall'agent)
        if "Walking" in tools_info:
            walking_info = tools_info["Walking"]
            invalidates = walking_info.get("invalidates", [])
            if "environment" in invalidates:
                self.memory.clear_cache(cache_type="environment")
                self.logger.info("[AGENT] ️ Cache ambiente invalidata da Walking")





    # ========================================
    # Modalità mock (terminale debug)
    # ========================================
    
    def cli_loop(self):
        """Loop CLI interattivo per testing"""
        print("\n" + "=" * 70)
        print("MODALITA MOCK - Debug Terminale")
        print(f"Input: {'AUDIO' if self.listen_mode else 'TESTO'}")
        print("=" * 70)
        
        while True:
            try:
                if self.listen_mode:
                    audio_file = self.record_audio(seconds=7)
                    if not audio_file:
                        continue
                    
                    user_input = self.transcribe_audio(audio_file)
                    os.remove(audio_file)
                    
                    if not user_input:
                        continue
                else:
                    user_input = input("\nTu: ")
                
                if not user_input:
                    continue
                
                if user_input.lower() in ['exit', 'quit']:
                    print("Arrivederci!")
                    break
                
                if user_input.lower() == 'help':
                    print("Comandi: exit, quit, help")
                    continue
                
                
                self.process_input(user_input)
            
            except KeyboardInterrupt:
                print("\n\nInterrotto. Arrivederci!\n")
                break
            except Exception as e:
                print(f"Errore: {e}")
                traceback.print_exc()
    
    def record_audio(self, seconds=10, fs=16000):
        """Registra audio da microfono"""
        print(f"\n[Recording] {seconds}s... Parla ora!")
        audio = sd.rec(int(seconds * fs), samplerate=fs, channels=1, dtype='int16')
        sd.wait()
        print("[Recording] Completato!")
        
        tmpfile = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        wavfile.write(tmpfile.name, fs, audio)
        return tmpfile.name
    
    def transcribe_audio(self, audio_file: str) -> str:
        """Trascrizione con Whisper API"""
        try:
            with open(audio_file, "rb") as f:
                transcript = openai.audio.transcriptions.create(
                    model="whisper-1",
                    file=f,
                    language="it"
                )
            
            text = transcript.text.strip()
            
            if len(text) < 3:
                return ""
            
            forbidden = ["amara.org", "sottotitoli", "[Musica]", "[Applausi]"]
            if any(phrase.lower() in text.lower() for phrase in forbidden):
                return ""
            
            return text
        
        except Exception as e:
            print(f"[Transcribe] Errore: {e}")
            return ""
    
    def start_timeout(self):
        """Avvia timeout ascolto"""
        self.cancel_timeout()
        self.is_listening_active = True
        self.listening_timer = threading.Timer(self.listening_timeout, self.timeout_handler)
        self.listening_timer.start()
    
    def cancel_timeout(self):
        """Cancella timeout ascolto"""
        if self.listening_timer:
            self.listening_timer.cancel()
            self.listening_timer = None
    
    def timeout_handler(self):
        """Handler timeout - riattiva conversazione"""
        self.is_listening_active = False
        output = self.run_react_agent("Ciao, sei ancora lì?")
        print(f"\nPepper: {output.get('output', '')}\n")
        self.start_timeout()
    
    
    # ========================================
    # Utility
    # ========================================
    
    def get_robot_controller(self):
        """Ritorna RobotController associato"""
        return self.robot_controller
    
    def cleanup(self):
        """Shutdown agent"""
        self.continue_background_processing = False
        time.sleep(0.2)
        self.cancel_timeout()
        self.logger.info("[AGENT] Shutdown completato")
        self.destroy_node()



def main(args=None):
    try:
        load_dotenv()
        
        rclpy.init(args=args)
        
        executor = SingleThreadedExecutor()
        
        agent_node = Agent(include_examples=True)
        
        rclpy.spin(agent_node, executor=executor)
        
        agent_node.cleanup()
        rclpy.shutdown()
        
    except Exception as e:
        print(f"ERRORE: {e}")
        traceback.print_exc()
        raise




if __name__ == '__main__':
    main()
