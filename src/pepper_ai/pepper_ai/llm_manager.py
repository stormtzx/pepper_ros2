# pepper_ai/llm_manager.py
"""
Istanze LLM centralizzate per tutti i moduli del sistema Pepper AI.
"""

import os
from anthropic import Anthropic
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI 
import requests
import rclpy
from rclpy.node import Node
import re



class LLMManager(Node):
    """Manager centralizzato per tutte le istanze LLM del sistema"""
    
    def __init__(self):
        super().__init__('llm_manager_node')

        self.declare_parameter('mock_mode', False)
        self.mock_mode = self.get_parameter('mock_mode').get_parameter_value().bool_value


        self.anthropic_key = os.getenv("ANTHROPIC_API_KEY")
        if not self.anthropic_key:
            raise RuntimeError("[LLM_MANAGER] ANTHROPIC_API_KEY non configurata")
        
        self.openai_key = os.getenv("OPENAI_API_KEY")
        if not self.openai_key:
            raise ValueError("[LLM_MANAGER] OPENAI_API_KEY non trovata!")
        

        # Prompt lazy
        self.joint_interpreter_prompt = None
        self.vision_prompt = None
        
        # Pre-carica prompts
        self.set_joint_interpreter_prompt()
        self.set_vision_prompt()
        # KGInterpreter ha già il prompt integrato nell'invoke
        
        # ================== 
        # 3 LLM PRE-CARICATI
        # ==================
        self.joint_interpreter_llm = ChatAnthropic(
            model="claude-haiku-4-5-20251001",
            temperature=0.0,
            max_tokens=512,
            api_key=self.anthropic_key
        )
        
        self.KG_manager = ChatAnthropic(
            model="claude-haiku-4-5-20251001",
            temperature=0.2,
            max_tokens=1024,
            api_key=self.anthropic_key
        )
        
        self.vision_vlm = Anthropic(api_key=self.anthropic_key) 
        '''
        self.vision_vlm = ChatAnthropic(
            model="claude-sonnet-4-20250514",
            temperature=0.3,
            max_tokens=2048,
            api_key=self.anthropic_key
        )
        '''

        if self.mock_mode:
            self.get_logger().info(f"Nodo llm_manager avviato correttamente in modalità MOCK")
        else:
            self.get_logger().info(f"Nodo llm_manager avviato correttamente in modalità REALE")



        
    
    # ============================================
    # METODI INVOKE - Gestiscono tutto internamente
    # ============================================
    def invoke_joint_interpreter_llm(self, user_input, with_examples=False):
        """Invoca LLM kinematics con output CSV"""
        
        if self.joint_interpreter_prompt is None:
            self.set_joint_interpreter_prompt()
        
        base_prompt = self.joint_interpreter_prompt
        
        if with_examples:
            if self.joint_interpreter_examples is None:
                self.set_joint_interpreter_examples()
            base_prompt = self.joint_interpreter_examples + "\n\n" + base_prompt
        
        full_prompt = (
            f"{base_prompt}\n\n"
            f"COMANDO UTENTE: {user_input}\n\n"
            f"═══════════════════════════════════════════════════════════════\n"
            f"FORMATO OUTPUT RICHIESTO (CSV):\n"
            f"═══════════════════════════════════════════════════════════════\n\n"
            f"nome_joint1,nome_joint2;angolo1_rad,angolo2_rad;velocità\n\n"
            f"ESEMPI: RShoulderPitch;-1.0;0.15\n\n"
            f"IMPORTANTE: Angoli in RADIANTI, no markdown, solo CSV\n"
        )
        
        response = self.joint_interpreter_llm.invoke(full_prompt)
        
        # ========================================
        # ESTRAZIONE TESTO ROBUSTA (MIGLIORATA)
        # ========================================
        try:
            content = response.content
            
            # Caso 1: Stringa diretta
            if isinstance(content, str):
                return content.strip()
            
            # Caso 2: Lista (Anthropic/Claude format)
            elif isinstance(content, list):
                extracted_text = []
                
                for item in content:
                    # 2a: Item è stringa
                    if isinstance(item, str):
                        extracted_text.append(item)
                    
                    # 2b: Item ha attributo 'text'
                    elif hasattr(item, 'text'):
                        extracted_text.append(item.text)
                    
                    # 2c: Item è dict con chiave 'text'
                    elif isinstance(item, dict):
                        if 'text' in item:
                            extracted_text.append(item['text'])
                        elif 'content' in item:
                            extracted_text.append(item['content'])
                
                # Unisci tutti i testi estratti
                if extracted_text:
                    return "\n".join(extracted_text).strip()
                
                # Fallback: converti lista a stringa
                return str(content)
            
            # Caso 3: Oggetto con attributo content
            elif hasattr(content, 'text'):
                return content.text.strip()
            
            # Caso 4: Fallback finale
            else:
                return str(content).strip()
        
        except Exception as e:
            # Log errore e ritorna fallback
            print(f"️ Errore estrazione risposta LLM: {e}")
            print(f"️ Tipo content: {type(response.content)}")
            print(f"️ Content raw: {response.content}")
            
            # Ultimo tentativo: converti tutto a stringa
            return str(response.content).strip()

            

    def invoke_kg_interpreter_llm(self, user_input: str) -> str:
        """
        LLM specializzato: Input naturale → {type, target, params}
        """
        
        prompt = f"""
        Sei esperto interprete Knowledge Graph.

        DOMANDA: "{user_input}"

        Rispondi SOLO con JSON (SOLO FUNZIONI GET):
        {{"type": "get", "target": "nome_target", "params": {{valori}}}}
        
        ═══════════════════════════════════════════════════════════════
        ️ QUERY MULTIPLE (gestite dal sistema):
        ═══════════════════════════════════════════════════════════════
        Se la query menziona PIÙ entità ("patologie E intolleranze"):
        → Scegli la PRIMA menzionata o la PIÙ SPECIFICA
        → L'agent principale eseguirà chiamate SEPARATE per ogni entità

        Esempi:
        "Patologie e intolleranze" → {{"type": "get", "target": "patologie"}}
        (il sistema chiamerà questo tool 2 volte: una per patologie, una per intolleranze)

        "Dati, peso e ricette" → {{"type": "get", "target": "anagrafica"}}
        (il sistema farà 3 chiamate separate)

        "Mostra tutto" → {{"type": "get", "target": "all"}}
        (singola chiamata con tutti i dati)

        ═══════════════════════════════════════════════════════════════
        GET TARGETS:
        ═══════════════════════════════════════════════════════════════
        - **anagrafica**: Dati base (nome, cognome, peso, altezza) [DEFAULT per "dati"]
        - **all**: TUTTI i dati (usa SOLO se esplicitamente richiesto "tutto", "completo", "mostra tutto")
        - **patologie**: Patologie attive
        - **intolleranze**: Intolleranze alimentari
        - **parametri_vitali**: Pressione, battito, temperatura
        - **cognitivo**: Stato cognitivo
        - **test_cognitivi**: Test cognitivi recenti
        - **nutrizionale**: Stato nutrizionale
        - **test_nutrizionali**: Test nutrizionali
        - **mobilita**: Stato mobilità
        - **test_mobilita**: Test mobilità
        - **attivita**: Attività consigliate
        - **attivita_fisiche**: Attività fisiche specifiche
        - **ricette**: Ricette adatte
        - **prescrizioni**: Prescrizioni mediche
        - **terapie**: Terapie fisiche
        - **memoria**: Memoria conversazionale
        

        ═══════════════════════════════════════════════════════════════
        ️ REGOLE FONDAMENTALI:
        ═══════════════════════════════════════════════════════════════
        1. Query con PIÙ entità → scegli la PRIMA/PIÙ SPECIFICA (il sistema gestisce multiple)
        2. "dati", "informazioni" generiche → **anagrafica** (NON "all")
        3. "tutto", "completo", "mostra tutto" → **all**
        4. Query specifica singola ("patologie", "peso") → target specifico
        5. **SEMPRE 1 SOLO JSON** (mai due separati)

        ═══════════════════════════════════════════════════════════════
        ESEMPI GET (SINGOLE):
        ═══════════════════════════════════════════════════════════════
        "Quali sono i miei dati?" → {{"type": "get", "target": "anagrafica", "params": {{}}}}
        "Quali patologie ho?" → {{"type": "get", "target": "patologie", "params": {{}}}}
        "Intolleranze alimentari?" → {{"type": "get", "target": "intolleranze", "params": {{}}}}
        "Quali ricette consigli?" → {{"type": "get", "target": "ricette", "params": {{}}}}
        "Pressione attuale?" → {{"type": "get", "target": "parametri_vitali", "params": {{}}}}
        "Test cognitivi recenti?" → {{"type": "get", "target": "test_cognitivi", "params": {{}}}}

        "Che attività posso svolgere con una scrivania?" → {{"type": "get", "target": "attività_consigliate_scrivania", "params": {{}}}}

        ═══════════════════════════════════════════════════════════════
        ESEMPI GET (MULTIPLE - scegli prima menzionata):
        ═══════════════════════════════════════════════════════════════
        "Patologie e intolleranze" → {{"type": "get", "target": "patologie", "params": {{}}}}
        "Intolleranze e patologie" → {{"type": "get", "target": "intolleranze", "params": {{}}}}
        "Dati, peso e ricette" → {{"type": "get", "target": "anagrafica", "params": {{}}}}
        "Ricette e attività per me" → {{"type": "get", "target": "ricette", "params": {{}}}}

        ═══════════════════════════════════════════════════════════════
        ESEMPI GET (TUTTO):
        ═══════════════════════════════════════════════════════════════
        "Mostra TUTTI I DATI" → {{"type": "get", "target": "all", "params": {{}}}}
        "Quadro completo dei miei dati" → {{"type": "get", "target": "all", "params": {{}}}}
        "Qualsiasi informazione su di me" → {{"type": "get", "target": "all", "params": {{}}}}

        ═══════════════════════════════════════════════════════════════
        Rispondi SOLO 1 JSON, niente altro testo!
        """
        
        return self.KG_manager.invoke(prompt).content.strip()






    def invoke_vision_vlm(self, image_b64, robot_x=None, robot_y=None, robot_theta=None, with_examples=False, request_bounding_boxes=True):
        """
        Invoca VLM con prompt pre-configurato per analisi ambiente compatibile con Walking.
        
        Args:
            image_b64: Immagine codificata base64
            robot_x, robot_y, robot_theta: Coordinate robot GLOBALI (opzionali, per context)
            with_examples: Se True, include esempi (riservato per futuro)
            request_bounding_boxes: Se True, richiede pixel_center (SEMPRE True per depth)
        
        Returns:
            str: Risposta VLM (JSON string con objects + coordinate + pixel_center)
        """
        if self.vision_vlm is None:
            raise RuntimeError("VLM client non disponibile")
        
        # Prepara prompt
        if self.vision_prompt is None:
            self.set_vision_prompt()
        
        prompt_composition = []
        
        #  MODIFICATO: Context robot (opzionale, per reference)
        if robot_x is not None and robot_y is not None and robot_theta is not None:
            prompt_composition.append(
                f"╔═══════════════════════════════════════════════════════╗\n"
                f"║ POSIZIONE GLOBALE ROBOT (per tuo reference):         ║\n"
                f"║ x={robot_x:.2f}m, y={robot_y:.2f}m, theta={robot_theta:.2f}rad      ║\n"
                f"║                                                       ║\n"
                f"║ IMPORTANTE: Le coordinate che fornisci devono essere ║\n"
                f"║ RELATIVE al robot (non globali), come spiegato sotto.║\n"
                f"╚═══════════════════════════════════════════════════════╝"
            )
                
        # Esempi (futuro)
        if with_examples:
            # TODO: Aggiungere esempi specifici per il VLM annotati (se necessario)
            pass
        
        # Prompt base (già completo)
        prompt_composition.append(self.vision_prompt)
        
        full_prompt = "\n\n".join(prompt_composition)
        
        # Invoca VLM
        response = self.vision_vlm.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2048,
            temperature=0.3,  # Bassa temperatura per stime coordinate consistenti
            system=[{
                "type": "text", 
                "text": (
                    "Sei un assistente robotico specializzato nell'analisi spaziale di ambienti "
                    "per robot mobili con visione computerizzata. "
                    "Le tue stime di coordinate devono essere compatibili con sistemi di navigazione "
                    "con obstacle avoidance e calcolo theta (direzione). "
                    "Fornisci sempre coordinate relative al robot e pixel_center per depth sensing."
                )
            }],
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image", 
                        "source": {
                            "type": "base64", 
                            "media_type": "image/jpeg", 
                            "data": image_b64
                        }
                    },
                    {
                        "type": "text", 
                        "text": full_prompt
                    }
                ]
            }]
        )
        
        # Estrai testo risposta
        response_text = response.content[0].text
        
        return response_text

    




#========================================= SEZIONE DEI PROMPT ===========================================


    # ============================================
    # JOINT INTERPRETER PROMPT
    # ============================================
 
    def set_joint_interpreter_prompt(self) -> None:
        """Prompt per IL TOOL di JOINT MOVEMENT+SETHAND espresso in  RADIANTI"""
        self.joint_interpreter_prompt = """
        ═══════════════════════════════════════════════════════════════
        CATEGORIA TOOL: SETJOINT+SETHAND (Giunti + Mani)
        MAPPATURA VERIFICATA - Pepper NAO - Valori in RADIANTI
        ═══════════════════════════════════════════════════════════════

        ️ GESTIONE COMANDI NON INTERPRETABILI:
        Se il comando NON è eseguibile (impossibile/ambiguo/pericoloso), ritorna:
        {
        "error": "not_interpretable",
        "reason": "Spiegazione breve del problema",
        "suggestion": "Comando alternativo suggerito (opzionale)"
        }

        Esempi NON interpretabili:
        - Movimenti impossibili: "fai la ruota", "salta", "corri"
        - Comandi ambigui: "muoviti", "fai qualcosa"
        - Richieste non motorie: "pensa", "ricorda"
        - Azioni pericolose: "rompi", "colpisci"

        ═══════════════════════════════════════════════════════════════


        === MANI (Non sono giunti, input binari) ===

        LHand, RHand:
        0 = APRIRE (mano aperta, dita distese)
        1 = CHIUDERE (pugno chiuso, dita piegate)

        ️ REGOLA CRITICA: "apri" = 0, "chiudi" = 1


        === GIUNTI (Articolazioni in RADIANTI) ===

        --- TESTA ---

        HeadYaw (-2.0857 a 2.0857 rad):
        DIMINUIRE (negativo) → testa gira a DESTRA
        AUMENTARE (positivo) → testa gira a SINISTRA
        Esempio: "Gira testa a sinistra 45°" → HeadYaw: 0.785 rad

        HeadPitch (-0.7068 a 0.4451 rad):
        DIMINUIRE (negativo) → testa va in ALTO
        AUMENTARE (positivo) → testa va in BASSO
        Esempio: "Alza la testa" → HeadPitch: -0.5 rad


        --- SPALLE ---

        LShoulderPitch (-2.0857 a 2.0857 rad) - Spalla SINISTRA:
        DIMINUIRE (negativo) → braccio sinistro va in ALTO
        AUMENTARE (positivo) → braccio sinistro va in BASSO
        Esempio: "Alza braccio sinistro" → LShoulderPitch: -1.0 rad

        RShoulderPitch (-2.0857 a 2.0857 rad) - Spalla DESTRA:
        DIMINUIRE (negativo) → braccio destro va in ALTO
        AUMENTARE (positivo) → braccio destro va in BASSO
        Esempio: "Alza braccio destro" → RShoulderPitch: -1.0 rad

        LShoulderRoll (0.0087 a 1.5620 rad) - Rotazione spalla SINISTRA - ️ SOLO POSITIVI:
        AUMENTARE (positivo, verso 1.5620) → braccio sinistro si allontana dal corpo
        NON può essere negativo
        Esempio: "Apri braccio sinistro lateralmente" → LShoulderRoll: 0.8 rad

        RShoulderRoll (-1.5620 a -0.0087 rad) - Rotazione spalla DESTRA - ️ SOLO NEGATIVI:
        DIMINUIRE (negativo, verso -1.5620) → braccio destro si allontana dal corpo
        NON può essere positivo
        Esempio: "Apri braccio destro lateralmente" → RShoulderRoll: -0.8 rad


        --- GOMITI ---

        LElbowYaw (-2.0857 a 2.0857 rad) - Rotazione avambraccio SINISTRO:
        DIMINUIRE (negativo) → rotazione ESTERNA (lontano dal corpo)
        AUMENTARE (positivo) → rotazione INTERNA (verso il corpo)
        Esempio: "Ruota avambraccio sinistro verso l'interno" → LElbowYaw: 0.8 rad

        RElbowYaw (-2.0857 a 2.0857 rad) - Rotazione avambraccio DESTRO:
        DIMINUIRE (negativo) → rotazione INTERNA (verso il corpo)
        AUMENTARE (positivo) → rotazione ESTERNA (lontano dal corpo)
        Esempio: "Ruota avambraccio destro interno" → RElbowYaw: -0.8 rad

        LElbowRoll (-1.5620 a -0.0087 rad) - Piegamento gomito SINISTRO - ️ SOLO NEGATIVI:
        DIMINUIRE (negativo, verso -1.5620) → gomito sinistro si PIEGA (mano verso spalla)
        AUMENTARE (verso -0.0087) → gomito sinistro si ESTENDE
        NON può essere positivo
        Esempio: "Piega gomito sinistro" → LElbowRoll: -1.0 rad

        RElbowRoll (0.0087 a 1.5620 rad) - Piegamento gomito DESTRO - ️ SOLO POSITIVI:
        AUMENTARE (positivo, verso 1.5620) → gomito destro si PIEGA (mano verso spalla)
        DIMINUIRE (verso 0.0087) → gomito destro si ESTENDE
        NON può essere negativo
        Esempio: "Piega gomito destro" → RElbowRoll: 1.0 rad


        --- POLSI ---

        LWristYaw (-1.8238 a 1.8238 rad) - Rotazione polso SINISTRO:
        DIMINUIRE (negativo) → polso sinistro ruota verso ESTERNO
        AUMENTARE (positivo) → polso sinistro ruota verso INTERNO
        Esempio: "Ruota polso sinistro verso l'interno" → LWristYaw: 0.8 rad

        RWristYaw (-1.8238 a 1.8238 rad) - Rotazione polso DESTRO:
        DIMINUIRE (negativo) → polso destro ruota verso INTERNO
        AUMENTARE (positivo) → polso destro ruota verso ESTERNO
        Esempio: "Ruota polso destro interno" → RWristYaw: -0.8 rad


        --- BACINO/GAMBE ---

        HipRoll (-0.5149 a 0.5149 rad):
        DIMINUIRE (negativo) → corpo si inclina a SINISTRA
        AUMENTARE (positivo) → corpo si inclina a DESTRA
        Esempio: "Inclina corpo a destra" → HipRoll: 0.3 rad

        HipPitch (-1.0385 a 1.0385 rad):*** 
        DIMINUIRE (negativo) → busto si piega AVANTI
        AUMENTARE (positivo) → busto si piega ALL'INDIETRO
        Esempio: "Piega busto in avanti" → HipPitch: -0.5 rad

        KneePitch (-0.5149 a 0.5149 rad):
        DIMINUIRE (negativo) → ginocchia si ESTENDONO (si piegano verso dietro)
        AUMENTARE (positivo) → ginocchia si FLETTONO (si piegano verso avanti)
        Esempio: "Fletti ginocchia" → KneePitch: 0.4 rad


        ═══════════════════════════════════════════════════════════════
        ATTENZIONE: RANGE ASIMMETRICI (sempre in RADIANTI)
        ═══════════════════════════════════════════════════════════════

        Alcuni joint hanno range asimmetrici:
        - LShoulderRoll: SOLO positivi (0.0087 a 1.5620 rad)
        - RShoulderRoll: SOLO negativi (-1.5620 a -0.0087 rad)
        - LElbowRoll: SOLO negativi (-1.5620 a -0.0087 rad)
        - RElbowRoll: SOLO positivi (0.0087 a 1.5620 rad)

        Se dai valori fuori dal range, il robot li clippa al limite più vicino.


        ═══════════════════════════════════════════════════════════════
        CONVERSIONI UTILI (gradi → radianti):
        ═══════════════════════════════════════════════════════════════

        15° = 0.26 rad
        30° = 0.52 rad
        45° = 0.79 rad
        60° = 1.05 rad
        90° = 1.57 rad
        120° = 2.09 rad

        Formula: radianti = gradi × π / 180


        ═══════════════════════════════════════════════════════════════
        CHECKLIST PRIMA DI RISPONDERE
        ═══════════════════════════════════════════════════════════════

        1.  Il comando è ESEGUIBILE dal robot Pepper?
        → Se NO: usa formato fallback con "error": "not_interpretable"

        2.  Valori in RADIANTI (non gradi)?
        3.  Valori nel range corretto?
        4.  Segno corretto per la direzione?
        5.  "sinistra" → valore negativo per Yaw?
        6.  "apri mano" → 0?
        7.  "chiudi mano" → 1?
        8.  Roll asimmetrici verificati?

        Se qualcosa non torna, CORREGGI PRIMA DI RISPONDERE.

        ═══════════════════════════════════════════════════════════════
        """



    def set_joint_interpreter_examples(self) -> None:
        """Esempi few-shot per joint_interpreter (RADIANTI)"""
        self.joint_interpreter_examples = """
        ═══════════════════════════════════════════════════════════════
        ESEMPI JOINT MOVEMENT+SETHAND (Few-Shot Learning) - Valori in RADIANTI
        ═══════════════════════════════════════════════════════════════


        ESEMPIO 1:
        Input: "alza il braccio sinistro"
        Output JSON: {"names": ["LShoulderPitch"], "angles": [-1.0], "speed": 0.2}


        ESEMPIO 2:
        Input: "apri la mano destra"
        Output JSON: {"names": ["RHand"], "angles": [0], "speed": 0.15}


        ESEMPIO 3:
        Input: "guarda a sinistra"
        Output JSON: {"names": ["HeadYaw"], "angles": [-0.785], "speed": 0.15}


        ESEMPIO 4:
        Input: "piega il gomito destro"
        Output JSON: {"names": ["RElbowRoll"], "angles": [1.2], "speed": 0.2}


        ESEMPIO 5:
        Input: "saluta con la mano"
        Output JSON: {"names": ["RShoulderPitch", "RElbowRoll", "RWristYaw"], "angles": [-1.4, 1.0, 0.5], "speed": 0.2}


        ESEMPIO 6 (COMANDO NON INTERPRETABILE):
        Input: "fai la ruota"
        Output JSON: {
        "error": "not_interpretable",
        "reason": "Movimento acrobatico impossibile per robot Pepper",
        "suggestion": "Posso muovere braccia, testa o mani. Prova: 'alza le braccia' o 'saluta'"
        }


        ESEMPIO 7 (COMANDO TROPPO GENERICO):
        Input: "muoviti"
        Output JSON: {
        "error": "not_interpretable",
        "reason": "Comando troppo generico, manca specificazione parte del corpo",
        "suggestion": "Specifica cosa muovere: 'muovi la testa a sinistra', 'alza il braccio destro' o 'apri la mano'"
        }


        ═══════════════════════════════════════════════════════════════
        """



    # ============================================
    # VISION PROMPT
    # ============================================

    def set_vision_prompt(self) -> None:
        """
        Prompt base per VLM - Ottimizzato per Walking con obstacle avoidance.
        Richiede coordinate relative al robot per calcolo theta (direzione).
        """
        self.vision_prompt = """Analizza questa immagine dell'ambiente catturata dal robot Pepper.

        SISTEMA DI RIFERIMENTO ROBOT (IMPORTANTE):
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        Il robot usa coordinate RELATIVE alla sua posizione:

                ↑ +X (AVANTI)
                │
                │
            ─────┼───── (Robot al centro)
            -Y ←─┼─→ +Y
                │
                ↓ -X (INDIETRO)

        - X: Distanza avanti/indietro (positivo=davanti al robot, negativo=dietro)
        - Y: Distanza laterale (positivo=SINISTRA del robot, negativo=DESTRA)
        - Z: Altezza (0=pavimento, positivo=sopra)

        NOTA: Da queste coordinate (x, y) verrà calcolato automaticamente THETA (angolo di rotazione)
        per far girare il robot verso l'oggetto con il sistema Walking + obstacle avoidance.


        INFORMAZIONI IMMAGINE:
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        - Risoluzione: 640x480 pixel (tipica per resolution=2)
        - Centro immagine: (320, 240)
        - Coordinate pixel: X da 0 (sinistra) a 640 (destra), Y da 0 (alto) a 480 (basso)


        TASK:
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        Rileva TUTTI gli oggetti visibili e restituisci un JSON con questa struttura:

        {
            "objects_count": <numero totale oggetti>,
            "objects": [
                {
                    "number": 1,
                    "name": "Nomeoggetto",
                    "position": "sinistra/centro-sinistra/centro/centro-destra/destra",
                    "coordinates": {
                        "x": <metri, distanza avanti dal robot, range 0-5>,
                        "y": <metri, distanza laterale, range -3 a +3 (negativo=destra, positivo=sinistra)>,
                        "z": <metri, altezza dal pavimento, opzionale>
                    },
                    "pixel_center": {
                        "x": <pixel X centro oggetto, intero 0-640>,
                        "y": <pixel Y centro oggetto, intero 0-480>
                    },
                    "distance": <distanza euclidea stimata in metri>,
                    "description": "breve descrizione visiva dell'oggetto"
                }
            ],
            "summary": "Descrizione generale ambiente in 1-2 frasi"
        }


        LINEE GUIDA PER LE STIME:
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        1. COORDINATE (x, y):
        - Sono STIME iniziali (verranno affinate con sensori depth camera)
        - Usa la prospettiva e le dimensioni degli oggetti per stimare distanze
        - Oggetti grandi/nitidi = vicini (x=0.5-2m)
        - Oggetti piccoli/sfocati = lontani (x=2-5m)

        2. PIXEL_CENTER:
        - CRITICO per la misurazione depth! Deve essere il CENTRO VISIVO dell'oggetto
        - Esempi:
            • Tavolo al centro: pixel_center: {"x": 320, "y": 350}
            • Sedia a sinistra: pixel_center: {"x": 150, "y": 300}
            • Armadio a destra: pixel_center: {"x": 520, "y": 240}

        3. POSITION (descrittiva):
        - "sinistra": oggetto nettamente a sinistra (y > 1.0m)
        - "centro-sinistra": leggermente a sinistra (y = 0.3-1.0m)
        - "centro": davanti dritto (y = -0.3 a +0.3m)
        - "centro-destra": leggermente a destra (y = -1.0 a -0.3m)
        - "destra": oggetto nettamente a destra (y < -1.0m)

        4. DISTANCE:
        - Distanza euclidea: sqrt(x² + y²)
        - Serve per decidere quanti step di 25cm fare


        
        CONVENZIONI SUL CAMPO "name" DELL'OGGETTO
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        1. Nel campo "name" del json, il nome dell'oggetto va restituito sempre con il formato: lettera iniziale MAIUSCOLA e resto MINUSCOLO
        2. Il campo "name" del json deve contenere una sola parola (salvo rari casi in cui è necessario usare più parole), le caratteristiche più specifiche puoi indicarle liberamente nella description
        (esempio: invece di "scrivania da ufficio" devi mettere "Scrivania" e nella "description" spieghi che è da ufficio)
        2.1. Come appendice del punto 2: NON usare underscore o caratteri speciali, per il nome oggetto.
        

        ESEMPIO OUTPUT VALIDO:
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        {
            "objects_count": 3,
            "objects": [
                {
                    "number": 1,
                    "name": "Tavolo",
                    "position": "centro",
                    "coordinates": {
                        "x": 1.5,
                        "y": 0.0,
                        "z": 0.75
                    },
                    "pixel_center": {
                        "x": 320,
                        "y": 340
                    },
                    "distance": 1.5,
                    "description": "Tavolo in legno rettangolare davanti al robot"
                },
                {
                    "number": 2,
                    "name": "Sedia",
                    "position": "sinistra",
                    "coordinates": {
                        "x": 1.2,
                        "y": 0.8,
                        "z": 0.85
                    },
                    "pixel_center": {
                        "x": 180,
                        "y": 310
                    },
                    "distance": 1.44,
                    "description": "Sedia in legno blu a sinistra del tavolo"
                },
                {
                    "number": 3,
                    "name": "Armadio",
                    "position": "destra",
                    "coordinates": {
                        "x": 2.0,
                        "y": -1.5,
                        "z": 2.0
                    },
                    "pixel_center": {
                        "x": 520,
                        "y": 220
                    },
                    "distance": 2.5,
                    "description": "Armadio alto in legno chiaro a destra"
                }
            ],
            "summary": "Stanza con tavolo centrale, sedia a sinistra e armadio a destra"
        }


        ️  REGOLE RIGIDE:
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        - Rispondi SOLO con JSON valido, nient'altro
        - Ogni nome dell'oggetto deve avere INIZIALE MAIUSCOLA e tutto il resto minuscolo
        - Ogni NOME dell'oggetto deve essere restituito senza attributi, es-> se vedi una sedia da ufficio allora : "Sedia" NON "Sedia da ufficio" 
        - Nessun commento, nessun testo aggiuntivo
        - Ogni oggetto DEVE avere pixel_center (serve per depth camera)
        - Coordinate devono rispettare il sistema di riferimento robot spiegato sopra
        - Se non sei sicuro di una coordinata, fai una stima ragionevole (meglio approssimata che assente)
        """


    
    def set_vision_examples(self) -> None:
        """Esempi few-shot per vision (riservato per futuro)"""
        self.vision_examples = """
═══════════════════════════════════════════════════════════════
ESEMPI ANALISI AMBIENTE (TODO: espandere con esempi reali)
═══════════════════════════════════════════════════════════════
"""




def main(args=None):
    rclpy.init(args=args)
    node = LLMManager()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
