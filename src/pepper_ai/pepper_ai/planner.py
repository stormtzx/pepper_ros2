from langchain_core.messages import HumanMessage

class Planner:
    """ Hints SEMANTICI per Claude 4.5 - SEQUENZE coi TUOI 11 TOOL!"""
    """+ MODALITA' REFLECTION in cui l'llm ragiona pianificando"""
    
    def __init__(self):

        self.intent_sequences = {
            "search": ["RobotStateTool","AnalyzeEnvironmentTool", "WalkingTool", "MotionTool"],
            "simple_move": ["RobotStateTool","MovingTool"],
            "person_tracking": ["TrackerTool", "WalkingTool"],
            "pointing": ["AnalyzeEnvironmentTool", "MotionTool"],
            "joint_gesture": ["SetJointAnglesTool"],
            "posture_animation": ["MotionTool"],
            "robot_state": ["RobotStateTool"],
            "user_data": ["KgInterpreterTool"],
            "test": ["ExecuteTestTool"],
            "register": ["RegisterUserTool"]
        }
        
        # Keywords → Intent
        self.keywords_to_intent = {
            ("trova", "cerca", "localizza", "dov'è", "oggetti", "vai", "cammina", "raggiungi", "avvicinati"): "search",
            ("guarda", "seguimi", "tracciami", "mi", "verso di me"): "person_tracking",
            ("mostra", "indica", "segnala", "punta"): "pointing",
            ("avanti", "indietro", "destra", "sinistra"): "simple_move",
            ("braccio", "mano", "testa", "gomito", "ginocchio"): "joint_gesture",
            ("saluta", "annuisci", "siediti", "alzati", "animazione"): "posture_animation",
            ("batteria", "stato", "posizione", "ostacoli"): "robot_state",
            ("patologie", "peso", "allergie", "ricette"): "user_data",
            ("test", "valutazione", "cognitivo"): "test",
            ("registrati", "profilo", "crea account"): "register"
        }
    

    def get_intent_sequence(self, text: str) -> str:
        """Trova sequenza tool per intent"""
        text_lower = text.lower()
        for keywords_set, intent in self.keywords_to_intent.items():
            if any(kw in text_lower for kw in keywords_set):
                sequence = " → ".join(self.intent_sequences[intent])
                return f"(POSSIBILE SEQUENZA) {intent.upper()}: {sequence}"
        return ""
    

    def get_prompt_hint(self, user_input: str) -> str:
        """ Hint pronto per prompt LLM"""
        sequence = self.get_intent_sequence(user_input)
        return f"\n{sequence}" if sequence else ""
    


    def agent_reflection(self, agent_node, 
                         critical_rules,cached_data, input_hint,
                         memory_context, available_tools, user_input, proposed_tools):
        
        """ RIFLESSIONE COMPLETA: Valida + Reindirizza ReAct"""
        
        # FORMATO TOOLS per LLM
        tools_summary = {name: tool.metadata.get('category', 'unknown') 
                        for name, tool in available_tools.items()}
        
        reflection_prompt = f"""
        === RIFLESSIONE SULLA PIANIFICAZIONE ===
        
        Qui di seguito viene presentato un quadro della situazione, sei nella fase che precede di poco l'applicazione dei tool.
        In questa modalità dovrai riflettere su ciò che stai per fare tenendo conto contestualmente di vari dati quali:
       
         - memoria di contesto (ultimi 10 messaggi scambiati con l'utente)
         - memoria cache: Tutto quanto è presente nei dati in cache (dati utente, tool usati di recente, risultati analisi ambientale ecc)
         - richiesta utente: quello che ha chiesto l'utente che rappresenta l'obiettivo della pianificazione
         - Intenti della richiesta: rappresentano gli ipotetici intenti dell'utente nella sua richiesta
         - tool proposti: tools che stavi per utilizzare prima di entrare in questa modalità
         - tool disponibili: tutti i tool che puoi utilizzare con relativa descrizione
         - critical_rules: ossia le regole da rispettare immancabilmnente

        Qui di seguito i dati appena detti: 

        RICHIESTA UTENTE: {user_input}
        
        INTENTI DELLA RICHIESTA: {input_hint}

        MEMORIA CACHE: {cached_data}
        
        ULTIMI 10 SCAMBI DI MESSAGGI CON L'UTENTE: {memory_context}

        TOOLS PROPOSTI: {proposed_tools}

        TOOL DISPONIBILI (in categorie):{tools_summary}

        ️ REGOLE CRITICHE: {critical_rules}

        ---

        A questo punto: 
        confronta la richiesta utente con i tool che stavi utilizzando, poi confronta questi con le regole critiche e cerca
        di capire se effettivamente i tool rispettano le regole e soddisfano la richiesta dell'utente. TIENI CONTO però anche
        del contesto, (quindi di ciò che è stato detto fino ad ora con l'utente, anche dei tools che hai utilizzato di recente
        e se serve puoi aiutarti con dati cachati), puoi eventualmente cambiare i tool da usare ricordando quali sono quelli 
        disponibili. L'importante è raggiungere l'obiettivo della richiesta. Fai delle valutazioni quindi utilizzando tutti i 
        dati disponibili al fine di pianificare e raggiungere correttamente l'obiettivo. Ricorda che la richiesta potrebbe 
        contenere degli intenti dell'utente che possono essere più o meno nascosti, valuta quindi anche gli hints in input.
        In casi estremi valuta se chiedere chiarimenti all'utente ma lascia questa opzione come ultima in assoluto ed evita 
        per quanto possibile.
        Considera anche che è possibile anche solo modificare anche solo l'argomento del tool e non necessariamente
        il tool stesso. Infine tieni conto anche che è anche possibile che la tua valutazione iniziale sui/sul tool da usare
        fosse corretta, in quel caso , oppure in caso non riuscissi a trovare opzioni che meglio soddisfano la richiesta, 
        allora procedi.
        
        Compila infine un JSON DICT che conterrà i tool che hai deciso di chiamare con i relativi argomenti, nel caso 
        i tools (e gli argomenti) che hai deciso fossero gli stessi di quelli in input allora reinseriscili nel dict:

        {{
            "nome_del_tool":{{"tipo_di_argomento_tool":"argomento_tool"}},
        }}

        
        Qui un esempio della struttura del dict 
        {{
            "RobotStateTool": {{"sensor_type": "all"}},
            "AnalyzeEnvironmentTool": {{}}
        }}
            
        """
        #  USA LLM dell'AGENT (nuovo invoke su stesso agent.)
        reflection = agent_node.llm.invoke([HumanMessage(content=reflection_prompt)])
        
        # Parse JSON robusto
        import re, json
        json_match = re.search(r'\{.*\}', reflection.content, re.DOTALL)
        reflection_result = json.loads(json_match.group()) 
        
        return reflection_result
