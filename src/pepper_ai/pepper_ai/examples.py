# pepperai/examples.py

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

class PepperExamples:
    """
    Esempi ottimizzati per Pepper Agent.
    - Ridotti a casi emblematici
    - Tool unificati (Motion, RobotState, Tracker)
    - Esempi multi-step per dipendenze tra tool
    """
    
    def __init__(self):
        self.multistep_examples = self.get_multistep_examples() #  (multi-step) ossia tool di varia natura usati assieme
        self.movement_examples = self.get_movement_examples()      # Moving + Walking
        self.motion_examples = self.get_motion_examples()          # SetJointAngles + Motion
        self.vision_examples = self.get_vision_examples()          # AnalyzeEnvironment + GetImage + Tracker
        self.robot_state_examples = self.get_robot_state_examples() # RobotState
        self.knowledge_examples = self.get_knowledge_examples()    # KgInterpreter + RegisterUser + ExecuteTest
    
#---------------------------------



    def get_all_examples(self):
        """Ritorna tutti gli esempi (16 totali)"""
        return (
            self.multistep_examples +
            self.movement_examples +
            self.motion_examples +
            self.vision_examples +
            self.robot_state_examples +
            self.knowledge_examples
        )
    
    def get_examples_by_category(self, category: str):
        """Ritorna esempi per categoria specifica"""
        category_map = {
            'multistep': self.multistep_examples,
            'movement': self.movement_examples,
            'motion': self.motion_examples,
            'vision': self.vision_examples,
            'robot_state': self.robot_state_examples,
            'knowledge': self.knowledge_examples
        }
        return category_map.get(category, [])


    # ============================================================================
    # MOBILITY EXAMPLES (5 esempi: 2 Moving + 3 Walking multi-step)
    # ============================================================================


    def get_multistep_examples(self) -> list:
        """
        Esempi di uso di più tool di diversa natura: 
        - RobotStateTool PRIMA di tutti i movimenti (equilibrio + batteria)
        - MovingTool: movimenti relativi precisi
        - WalkingTool: navigazione verso oggetti
        """
        return [
            # ====================================================================
            # ESEMPIO 1: RobotState → AnalyzeEnvironment → Walking (NAVIGAZIONE)
            # ====================================================================
            HumanMessage(content="Vai alla porta"),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "RobotStateTool",
                    "args": {"sensor_type": "all"},
                    "id": "check_state_door"
                }]
            ),
            ToolMessage(
                content='{"battery": {"charge_percent": 85.2, "charging": false}, "imu": {"angle_x": 0.1, "angle_y": 0.0}, "sonar": {"front": 2.5, "back": 1.8}}',
                tool_call_id="check_state_door"
            ),
            AIMessage(
                content=" Batteria 85% OK, equilibrio stabile, ostacoli lontani. Procedo con analisi.",
                tool_calls=[{
                    "name": "AnalyzeEnvironment",
                    "args": {},
                    "id": "analyze_for_door"
                }]
            ),
            ToolMessage(
                content='{"objects": [{"name": "porta", "coordinates": {"x": 3.0, "y": 0.5}, "theta": 0.16}]}',
                tool_call_id="analyze_for_door"
            ),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "Walking",
                    "args": {"x": 3.0, "y": 0.5, "theta": 0.16},
                    "id": "walk_to_door"
                }]
            ),
            ToolMessage(
                content="Movimento completato con successo verso posizione (3.00, 0.50, 0.160).",
                tool_call_id="walk_to_door"
            ),
            AIMessage(content="Sono arrivato alla porta"),

            # ====================================================================
            # ESEMPIO 2: RobotState → Tracker → Walking (TRACKING PERSONA)
            # ====================================================================
            HumanMessage(content="Pepper, vieni verso di me"),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "RobotStateTool",
                    "args": {"sensor_type": "all"},
                    "id": "check_state_user"
                }]
            ),
            ToolMessage(
                content='{"battery": {"charge_percent": 92.1}, "imu": {"angle_x": 0.05}, "sonar": {"front": 3.2}}',
                tool_call_id="check_state_user"
            ),
            AIMessage(
                content=" Stato OK. Traccio la tua posizione.",
                tool_calls=[{
                    "name": "Tracker",
                    "args": {"operation": "get_coordinates"},
                    "id": "track_user_position"
                }]
            ),
            ToolMessage(
                content="Coordinate persona: x=2.5, y=1.0, theta=0.3",
                tool_call_id="track_user_position"
            ),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "Walking",
                    "args": {"x": 2.5, "y": 1.0, "theta": 0.3},
                    "id": "walk_to_user"
                }]
            ),
            ToolMessage(
                content="Movimento completato con successo verso posizione (2.50, 1.00, 0.300).",
                tool_call_id="walk_to_user"
            ),
            AIMessage(content="Eccomi! Sono arrivato da te"),

            # ====================================================================
            # ESEMPIO 3: RobotState → AnalyzeEnvironment → Walking → Motion
            # ====================================================================
            HumanMessage(content="Vai al tavolo e salutami"),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "RobotStateTool",
                    "args": {"sensor_type": "all"},
                    "id": "check_state_table"
                }]
            ),
            ToolMessage(
                content='{"battery": {"charge_percent": 78.5}, "sonar": {"front": 2.8}}',
                tool_call_id="check_state_table"
            ),
            AIMessage(
                content=" Batteria 78% OK. Cerco il tavolo.",
                tool_calls=[{
                    "name": "AnalyzeEnvironment",
                    "args": {},
                    "id": "find_table"
                }]
            ),
            ToolMessage(
                content='{"objects": [{"name": "tavolo", "coordinates": {"x": 2.0, "y": 0.5}, "theta": 0.25}]}',
                tool_call_id="find_table"
            ),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "Walking",
                    "args": {"x": 2.0, "y": 0.5, "theta": 0.25},
                    "id": "walk_to_table"
                }]
            ),
            ToolMessage(
                content="Movimento completato con successo verso posizione (2.00, 0.50, 0.250).",
                tool_call_id="walk_to_table"
            ),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "Motion",
                    "args": {
                        "operation": "play_animation",
                        "animation_type": "wave",
                        "side": "right"
                    },
                    "id": "wave_hello"
                }]
            ),
            ToolMessage(
                content=" Animazione 'wave' completata con successo",
                tool_call_id="wave_hello"
            ),
            AIMessage(content="Sono arrivato al tavolo e ti ho salutato!"),

            # ====================================================================
            # ESEMPIO 4: BATTERIA INSUFFICIENTE → NO MOVIMENTO
            # ====================================================================
            HumanMessage(content="Pepper, puoi venire qui da me?"),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "RobotStateTool",
                    "args": {"sensor_type": "all"},
                    "id": "check_battery_critical"
                }]
            ),
            ToolMessage(
                content='{"battery": {"charge_percent": 8.2, "charging": false}, "imu": {"angle_x": 0.0}}',
                tool_call_id="check_battery_critical"
            ),
            AIMessage(content=(
                " Batteria CRITICA: solo 8.2% \n\n"
                "Non posso muovermi per preservare l'energia residua.\n"
                "Rimango fermo e ti parlo da qui.\n\n"
            )),


            # ====================================================================
            # ANALYZE_ENVIRONMENT - Ricerca multistep con fallback con rotazioni 
            # ====================================================================

            HumanMessage(content="Pepper, puoi trovare il telecomando?"),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "AnalyzeEnvironment",
                    "args": {"target_object": "telecomando"},
                    "id": "search_remote_1"
                }]
            ),
            ToolMessage(
                content="""{
                    "objects_count": 3,
                    "objects": [
                        {
                            "name": "Sedia",
                            "description": "sedia da ufficio nera",
                            "coordinates": {"x": 1.2, "y": 0.5},
                            "suggested_actions": [
                                {"id": "Sollevamento delle gambe", "type": "AttivitàFisica", "label": "Sollevamento delle gambe"},
                                {"id": "Stretching delle braccia", "type": "AttivitàFisica", "label": "Stretching delle braccia"},
                                {"id": "Stretching del collo", "type": "AttivitàFisica", "label": "Stretching del collo"}
                            ]
                        },
                        {
                            "name": "Scrivania",
                            "description": "scrivania in legno con computer",
                            "coordinates": {"x": 2.1, "y": 1.0},
                            "suggested_actions": [
                                {"id": "scrivere una breve poesia", "type": "Attività", "label": "scrivere una breve poesia"},
                                {"id": "Creazione Di Rebus", "type": "Attività", "label": "Creazione Di Rebus"},
                                {"id": "dipingere", "type": "Attività", "label": "dipingere"}
                            ]
                        },
                        {
                            "name": "Lampada",
                            "description": "lampada da tavolo accesa",
                            "coordinates": {"x": 0.8, "y": 1.5},
                            "suggested_actions": [
                                {"id": "leggere un libro", "type": "Attività", "label": "leggere un libro"}
                            ]
                        }
                    ],
                    "summary": "Nessun telecomando visibile nel campo visivo attuale"
                }""",
                tool_call_id="search_remote_1"
            ),
            AIMessage(
                content="Non vedo il telecomando nel campo visivo attuale. Ruoto di 180° a destra per controllare meglio.",
                tool_calls=[{
                        "name": "Moving",
                        "args": {
                            "x": 0.0,
                            "y": 0.0,
                            "theta": -3.14
                        },
                        "id": "rotate_180_right"
                    }]
            ),
            ToolMessage(
                content="Rotazione completata",
                tool_call_id="rotate_180_right"
            ),
            AIMessage(
                content="Rotazione completata. Rieseguo l'analisi ambientale...",
                tool_calls=[{
                    "name": "AnalyzeEnvironment",
                    "args": {"target_object": "telecomando"},
                    "id": "search_remote_2"
                }]
            ),
            ToolMessage(
                content="""{
                    "objects_count": 4,
                    "objects": [
                        {
                            "name": "Cuffie",
                            "description": "cuffie nere sul divano",
                            "coordinates": {"x": -1.5, "y": 2.0},
                            "suggested_actions": [
                                {"id": "ascoltare musica", "type": "Attività", "label": "ascoltare musica"}
                            ]
                        },
                        {
                            "name": "Libro",
                            "description": "libro aperto sul divano",
                            "coordinates": {"x": -0.8, "y": 1.8},
                            "suggested_actions": [
                                {"id": "leggere un libro", "type": "Attività", "label": "leggere un libro"}
                            ]
                        },
                        {
                            "name": "Quaderno",
                            "description": "quaderno con appunti",
                            "coordinates": {"x": -1.2, "y": 2.5},
                            "suggested_actions": [
                                {"id": "scrivere una breve poesia", "type": "Attività", "label": "scrivere una breve poesia"},
                                {"id": "Creazione Di Rebus", "type": "Attività", "label": "Creazione Di Rebus"}
                            ]
                        },
                        {
                            "name": "Sedia",
                            "description": "sedia vicino al divano",
                            "coordinates": {"x": -1.6, "y": 1.9},
                            "suggested_actions": [
                                {"id": "Sollevamento delle gambe", "type": "AttivitàFisica", "label": "Sollevamento delle gambe"},
                                {"id": "Stretching delle braccia", "type": "AttivitàFisica", "label": "Stretching delle braccia"}
                            ]
                        }
                    ],
                    "summary": "TELECOMANDO TROVATO sulla mensola a 2.4m, angolo 245°"
                    }""",
                tool_call_id="search_remote_2"
            ),
            AIMessage(
                content=(
                    " TELECOMANDO TROVATO!\n\n"
                    "È sulla mensola vicino al computer e monitor.\n"
                    "Ora se vuoi potremmo guardare un film insieme!\n\n"      
                )
            ),
        ]




    def get_movement_examples(self) -> list:
        """
        Esempi di MOBILITY: MovingTool e WalkingTool
        - MovingTool: movimenti relativi precisi (coordinate numeriche)
        - WalkingTool: navigazione verso oggetti (integrato con vision)
        """
        return [
            # ====================================================================
            # MOVING - Movimenti relativi semplici
            # ====================================================================
            
            # ESEMPIO 1: Avanza dritto
            HumanMessage(content="Vai avanti di 1 metro"),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "Moving",
                    "args": {
                        "x": 1.0,
                        "y": 0.0,
                        "theta": 0.0
                    },
                    "id": "move_forward"
                }]
            ),
            ToolMessage(
                content="Movimento completato con successo verso posizione (1.0, 0.0, 0.0)",
                tool_call_id="move_forward"
            ),
            AIMessage(content="Mi sono spostato avanti di 1 metro"),
            
            # ESEMPIO 2: Rotazione
            HumanMessage(content="Ruota di 90 gradi a destra"),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "Moving",
                    "args": {
                        "x": 0.0,
                        "y": 0.0,
                        "theta": -1.571  # -90° in radianti
                    },
                    "id": "rotate_right"
                }]
            ),
            ToolMessage(
                content="Movimento completato con successo verso posizione (0.0, 0.0, -1.571)",
                tool_call_id="rotate_right"
            ),
            AIMessage(content="Ho ruotato di 90 gradi verso destra"),
            
        ]


    # ============================================================================
    # MOTION EXAMPLES (3 esempi: 1 SetJointAngles + 2 Motion)
    # ============================================================================

    def get_motion_examples(self) -> list:
        """
        Esempi di MOTION: SetJointAnglesTool e MotionTool
        - SetJointAngles: movimenti articolazioni (delega a LLM kinematics)
        - Motion: posture, animazioni, point_object, set_state
        """
        return [
            # ====================================================================
            # SETJOINTANGLES - Delega a LLM specializzato
            # ====================================================================
            
            HumanMessage(content="Alza il braccio destro"),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "SetJointAngles",
                    "args": {
                        "user_command": "alza il braccio destro"
                    },
                    "id": "raise_right_arm"
                }]
            ),
            ToolMessage(
                content=" Giunti mossi: RShoulderPitch, RShoulderRoll",
                tool_call_id="raise_right_arm"
            ),
            AIMessage(content="Ho alzato il braccio destro"),
            
            # ====================================================================
            # MOTION - Tool unificato (posture, animation, point, state)
            # ====================================================================
            
            # ESEMPIO 1: Postura
            HumanMessage(content="Mettiti in piedi"),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "Motion",
                    "args": {
                        "operation": "set_posture",
                        "posture_name": "Stand",
                        "speed": 0.3
                    },
                    "id": "stand_posture"
                }]
            ),
            ToolMessage(
                content=" Postura 'Stand' impostata con successo",
                tool_call_id="stand_posture"
            ),
            AIMessage(content="Eccomi in piedi"),
            
            # ESEMPIO 2: Animazione
            HumanMessage(content="Fai ciao con la mano"),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "Motion",
                    "args": {
                        "operation": "play_animation",
                        "animation_type": "wave",
                        "side": "right"
                    },
                    "id": "wave_animation"
                }]
            ),
            ToolMessage(
                content=" Animazione 'wave' completata con successo",
                tool_call_id="wave_animation"
            ),
            AIMessage(content="Ciao! Ti ho salutato"),
        ]


    # ============================================================================
    # VISION EXAMPLES (5 esempi: 1 AnalyzeEnv + 1 GetImage + 3 Tracker)
    # ============================================================================
    def get_vision_examples(self) -> list:
        """
        Esempi di VISION: AnalyzeEnvironmentTool, GetImageTool, TrackerTool
        - AnalyzeEnvironment: VLM analizza ambiente + suggerisce azioni
        - GetImage: cattura foto
        - Tracker: tracking volto/persona + coordinate + emozioni + start/stop
        """
        return [
            
    # ====================================================================
    # ANALYZE_ENVIRONMENT - VLM analisi ambiente + proposte di azioni
    # ====================================================================

    HumanMessage(content="Cosa vedi intorno a te?"),
    AIMessage(
        content="",
        tool_calls=[{
            "name": "AnalyzeEnvironment",
            "args": {},
            "id": "analyze_room"
        }]
    ),
    ToolMessage(
        content="""{
        "objects_count": 4,
        "objects": [
            {
                "name": "scrivania",
                "description": "Scrivania color crema con ripiani",
                "coordinates": {"x": -0.8, "y": 1.1, "z": 0.75},
                "theta": 2.186,
                "distance": 1.36,
                "suggested_actions": [
                    {
                        "id": "scrivere una breve poesia",
                        "type": "Attività",
                        "label": "scrivere una breve poesia"
                    },
                    {
                        "id": "Creazione Di Rebus",
                        "type": "Attività",
                        "label": "Creazione Di Rebus"
                    },
                    {
                        "id": "dipingere",
                        "type": "Attività",
                        "label": "dipingere"
                    }
                ]
            },
            {
                "name": "sedia",
                "description": "Sedia in legno teal",
                "coordinates": {"x": -0.5, "y": 0.8, "z": 0.85},
                "theta": 2.129,
                "distance": 0.94,
                "suggested_actions": [
                    {
                        "id": "Sollevamento delle gambe",
                        "type": "AttivitàFisica",
                        "label": "Sollevamento delle gambe"
                    },
                    {
                        "id": "Stretching delle braccia",
                        "type": "AttivitàFisica",
                        "label": "Stretching delle braccia"
                    },
                    {
                        "id": "Stretching del collo",
                        "type": "AttivitàFisica",
                        "label": "Stretching del collo"
                    }
                ]
            },
            {
                "name": "quaderno",
                "description": "Quaderno appoggiato sulla scrivania",
                "coordinates": {"x": -0.7, "y": 1.0, "z": 0.8},
                "theta": 2.0,
                "distance": 1.20,
                "suggested_actions": [
                    {
                        "id": "scrivere una breve poesia",
                        "type": "Attività",
                        "label": "scrivere una breve poesia"
                    },
                    {
                        "id": "Creazione Di Rebus",
                        "type": "Attività",
                        "label": "Creazione Di Rebus"
                    }
                ]
            },
            {
                "name": "cuffie",
                "description": "Cuffie appoggiate accanto al monitor",
                "coordinates": {"x": -0.6, "y": 1.2, "z": 0.8},
                "theta": 2.1,
                "distance": 1.30,
                "suggested_actions": [
                    {
                        "id": "ascoltare musica",
                        "type": "Attività",
                        "label": "ascoltare musica"
                    }
                ]
            }
        ],
        "summary": "Stanza con scrivania, sedia, quaderno e cuffie sulla postazione di lavoro"
    }""",
        tool_call_id="analyze_room"
    ),
    AIMessage(
        content=(
            "Intorno a me vedo una scrivania color crema con ripiani, una sedia in legno teal, "
            "un quaderno appoggiato sulla scrivania e delle cuffie vicino al monitor.\n\n"
            "Se ti va, sulla scrivania e con il quaderno potremmo scrivere insieme una breve poesia "
            "oppure creare un piccolo rebus, o anche dedicarci a dipingere qualcosa che ti piace.\n"
            )
            ),


            # ====================================================================
            # GETIMAGE - Cattura foto
            # ====================================================================
            
            HumanMessage(content="Scatta una foto"),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "GetImage",
                    "args": {
                        "camera_index": 0,
                        "resolution": 3
                    },
                    "id": "take_picture"
                }]
            ),
            ToolMessage(
                content=" Foto scattata con successo (Camera: 0, Risoluzione: K4VGA)",
                tool_call_id="take_picture"
            ),
            AIMessage(content="Fatto! Ho scattato la foto"),
            
            # ====================================================================
            # TRACKER - Start tracking
            # ====================================================================
            
            HumanMessage(content="Pepper, guardami"),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "Tracker",
                    "args": {
                        "operation": "start_tracking",
                        "target_name": "Face",
                        "distance": 1.5
                    },
                    "id": "start_face_tracking"
                }]
            ),
            ToolMessage(
                content=" Tracking avviato per target 'Face' con distanza 1.50m",
                tool_call_id="start_face_tracking"
            ),
            AIMessage(content="Perfetto! Ora ti sto guardando e seguirò i tuoi movimenti"),
            
            # ====================================================================
            # TRACKER - Get emotion
            # ====================================================================
            
            HumanMessage(content="Pepper come ti sembra il mio umore?"),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "Tracker",
                    "args": {
                        "operation": "get_emotion"
                    },
                    "id": "detect_emotion"
                }]
            ),
            ToolMessage(
                content="Emozione rilevata: happy (confidenza: 0.87)",
                tool_call_id="detect_emotion"
            ),
            AIMessage(content="Ti vedo felice! Noto che sei di buon umore, con una confidenza dell'87%"),
            
            # ====================================================================
            # TRACKER - Stop tracking
            # ====================================================================
            
            HumanMessage(content="Pepper, smetti di guardarmi"),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "Tracker",
                    "args": {
                        "operation": "stop_tracking"
                    },
                    "id": "stop_face_tracking"
                }]
            ),
            ToolMessage(
                content=" Tracking fermato con successo",
                tool_call_id="stop_face_tracking"
            ),
            AIMessage(content="Va bene, ho smesso di seguirti con lo sguardo"),
        ]


    # ============================================================================
    # ROBOT STATE EXAMPLES (1 esempio multi-sensor)
    # ============================================================================
    def get_robot_state_examples(self) -> list:
        """
        Esempi di ROBOT STATE: RobotStateTool
        - Sensori: battery, sonar, bumper, imu, head_touch, hand_touch
        """
        return [
            # ====================================================================
            # ESEMPIO 1: Batteria
            # ====================================================================
            
            HumanMessage(content="Pepper hai fame?"),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "RobotState",
                    "args": {
                        "sensor": "battery"
                    },
                    "id": "check_battery"
                }]
            ),
            ToolMessage(
                content="Batteria - Carica: 45.0%, Corrente: 1.50A, Temperatura: 30.0°C, In carica: False",
                tool_call_id="check_battery"
            ),
            AIMessage(content="Comincio ad avere un po' di appetito, la mia batteria è al 45%"),

            # ====================================================================
            # ESEMPIO 2: IMU (sensori inerziali - equilibrio)
            # ====================================================================
            
            HumanMessage(content="Pepper sei in equilibrio?"),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "RobotState",
                    "args": {
                        "sensor": "imu"
                    },
                    "id": "check_imu"
                }]
            ),
            ToolMessage(
                content="IMU - Accel: (0.15, -0.08, 9.81) m/s², Gyro: (0.02, -0.01, 0.00) rad/s, Angoli: Roll=0.05, Pitch=-0.03 rad",
                tool_call_id="check_imu"
            ),
            AIMessage(content="Sì, sono perfettamente in equilibrio! I miei sensori inerziali confermano che la mia postura è stabile"),
        ]


    # ============================================================================
    # KNOWLEDGE EXAMPLES (4 esempi: 2 KG + 1 Register + 1 Test)
    # ============================================================================

    def get_knowledge_examples(self) -> list:
        """
        Esempi di KNOWLEDGE: KgInterpreterTool, RegisterUserTool, ExecuteTestTool
        - KgInterpreter: GET/SET dati Knowledge Graph (delega a LLM KG)
        - RegisterUser: form registrazione (batch autonomo)
        - ExecuteTest: test clinici MiniCog/Mobilità/MUST (batch autonomo)
        """
        return [
            # ====================================================================
            # KGINTERPRETER - GET
            # ====================================================================
            
            HumanMessage(content="Quali sono le mie patologie?"),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "KgInterpreter",
                    "args": {
                        "query": "Quali sono le mie patologie?"
                    },
                    "id": "kg_get_pathologies"
                }]
            ),
            ToolMessage(
                content=""" **PATOLOGIE** (KG_get_pathologies)
    Trovati 2 record:
    [
        {"id": "Ipertensione", "descrizione": "Pressione sanguigna elevata"},
        {"id": "Diabete", "descrizione": "Zucchero alto nel sangue"}
    ]""",
                tool_call_id="kg_get_pathologies"
            ),
            AIMessage(content="Hai registrato Ipertensione e Diabete. Vuoi informazioni su una specifica patologia?"),
            
            # ====================================================================
            # KGINTERPRETER - SET
            # ====================================================================
            
            HumanMessage(content="Il mio peso è ora 78kg"),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "KgInterpreter",
                    "args": {
                        "query": "Peso 78kg"
                    },
                    "id": "kg_set_weight"
                }]
            ),
            ToolMessage(
                content=" **ANAGRAFICA_SET** (KG_set_anziano_anagrafica)\nAnagrafica aggiornata: peso 78kg",
                tool_call_id="kg_set_weight"
            ),
            AIMessage(content="Perfetto! Ho aggiornato il tuo peso a 78kg"),
            
            # ====================================================================
            # REGISTERUSER - Batch autonomo
            # ====================================================================
            
            HumanMessage(content="Pepper, voglio registrarmi"),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "RegisterUser",
                    "args": {},
                    "id": "register_new_user"
                }]
            ),
            ToolMessage(
                content=""" Registrazione completata!
                 Mario Rossi
                 Altezza: 170cm
                ️ Peso: 72kg
                 Intolleranze: Nessuna
                 Patologie: Nessuna
                 Registrato: 2025-12-16 17:30:00""",
                tool_call_id="register_new_user"
            ),
            AIMessage(content="Benvenuto Mario! La tua registrazione è completata con successo"),
            
            # ====================================================================
            # EXECUTETEST - Batch autonomo
            # ====================================================================
            
            HumanMessage(content="Pepper, vorrei fare il test cognitivo"),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "ExecuteTest",
                    "args": {
                        "test_type": "minicog",
                        "user_id": "current_user"
                    },
                    "id": "run_minicog_test"
                }]
            ),
            ToolMessage(
                content=""" Test 'minicog' completato!

     MiniCog Score: 12/15
     Possibile lieve decadimento cognitivo

     Tutti i dati sono stati salvati nel database""",
                tool_call_id="run_minicog_test"
            ),
            AIMessage(content="Ho completato il test MiniCog. Il tuo punteggio è 12 su 15, che indica un possibile lieve decadimento cognitivo. I risultati sono stati salvati nel database per monitorare l'evoluzione nel tempo"),
        ]
