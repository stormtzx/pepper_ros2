# pepper_ai/shared_memory.py

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage
from typing import List, Dict, Optional, Union
from datetime import datetime
from enum import Enum
import numpy as np
from .examples import PepperExamples #type:ignore
import time
import re


class SimilarityMethod(Enum):
    """Metodi disponibili per calcolo similarità"""
    JACCARD = "jaccard"
    COSINE_EMBEDDING = "cosine_embedding"
    LEVENSHTEIN = "levenshtein"


class SharedMemory:
    def __init__(self, agent_node, preload_examples: bool = True):
        self.chat_memory = InMemoryChatMessageHistory()
        
        self.agent_node = agent_node #Viene ricevuto l'agent node per utilità  e per logging
        self.logger=agent_node.get_logger() #Logger dell'agent usato anche qui


        # SEPARATI: esempi statici vs episodi runtime
        self.few_shot_examples = []      # ← SOLO esempi (statici)
        self.episodic_memory = []        # ← SOLO runtime (dinamici)

        self.cached_pending_tools = None  # Prende forma nell'apposita funzione, diventando-> {"tools_info": dict, "retry_count": int}



        # Variabili per cache informazioni
        self.cached_user_info={
                                "nome": None,
                                "cognome": None,
                                "altezza": None,  # in metri
                                "peso": None,  # in kg
                                "patologie": [],
                                "intolleranze": [],
                                "registrato": False,
                                "test_svolti":[],
                            }
        
        self.cached_environment_analysis="" 
        # NB: NON è necessaria la cache per il robot_state perché sono dei dati costantemente pubblicati sul topic unificato
        
        self.cached_last_used_tools=None


        self.similarity_threshold = 0.85
        self.similarity_method = SimilarityMethod.JACCARD
        self.embedding_cache = {}
        self.embedding_model = None
        
        if preload_examples:
            self.load_examples()
    


    
    # ========================================
    # ESEMPI FEW-SHOT (separati dalla memoria episodica)
    # ========================================
    

    def load_examples(self) -> None:
        """Carica esempi few-shot (SEPARATI da episodic_memory)"""
        examples = PepperExamples()
        self.few_shot_examples = examples.get_all_examples()
        
        print(f"[SharedMemory] Caricati {len(self.few_shot_examples)} messaggi few-shot")

    # ========================================
    # CONVERSAZIONE (chat history)
    # ========================================
    
    def add_user_message(self, message: str) -> None:
        """Aggiunge messaggio utente alla conversazione"""
        if message:
            self.chat_memory.add_user_message(message)
    
    def add_ai_message(self, message: str) -> None:
        """Aggiunge risposta AI alla conversazione"""
        if message:
            self.chat_memory.add_ai_message(message)
    
    def add_exchange(self, user_input: str, ai_response: str) -> None:
        """Aggiunge coppia domanda-risposta alla conversazione"""
        if ai_response:
            self.add_user_message(user_input)
            self.add_ai_message(ai_response)
    
    def add_system_message(self, message: str) -> None:
        """Aggiunge notifica di sistema alla conversazione"""
        if message:
            self.chat_memory.add_ai_message(f"[SYSTEM] {message}")
    
    def get_messages(self, max_recent: int = 20) -> List[Union[HumanMessage, AIMessage]]:
        """
        Ritorna messaggi conversazione recenti
        
        Args:
            max_recent: Numero massimo messaggi da ritornare (default 20)
        
        Returns:
            Lista messaggi LangChain (ultimi N)
        """
        all_msgs = self.chat_memory.messages
        return all_msgs[-max_recent:] if len(all_msgs) > max_recent else all_msgs
    
    def clear_conversation(self) -> None:
        """Cancella tutta la conversazione"""
        self.chat_memory.clear()
    


    

    def add_episode(self, episode: dict) -> None:
        """
        Aggiunge episodio generico alla memoria
        
        Args:
            episode: Dict con info episodio (deve avere "type")
        """
        if "timestamp" not in episode:
            episode["timestamp"] = datetime.now().isoformat()
        if "timestamp_unix" not in episode:
            episode["timestamp_unix"] = time.time()
        
        self.episodic_memory.append(episode)
        




    # ========================================
    # CACHE MANAGEMENT
    # ========================================

    def set_cache_user_info(self, nome=None, cognome=None, altezza=None, peso=None, patologie=None, intolleranze=None, registrato=None, test_svolti=None):
        """
        Aggiorna cache dati utente.
        
        Args:
            nome: Nome utente
            cognome: Cognome utente
            altezza: Altezza in m
            peso: Peso in kg
            patologie: Lista patologie (es: ["Diabete tipo 2", "Ipertensione"])
            intolleranze: Lista intolleranze (es: ["Lattosio", "Glutine"])
        """
        if nome is not None:
            self.cached_user_info["nome"] = nome
        if cognome is not None:
            self.cached_user_info["cognome"] = cognome
        if altezza is not None:
            self.cached_user_info["altezza"] = altezza
        if peso is not None:
            self.cached_user_info["peso"] = peso
        if patologie is not None:
            self.cached_user_info["patologie"] = patologie if isinstance(patologie, list) else [patologie]
        if intolleranze is not None:
            self.cached_user_info["intolleranze"] = intolleranze if isinstance(intolleranze, list) else [intolleranze]
        if registrato is not None:
            self.cached_user_info["registrato"] = registrato
        if test_svolti is not None:
            self.cached_user_info["test_svolti"] = test_svolti

        self.logger.info(f"[MEMORY] Cache user_info aggiornata)")


    def set_cache_environment_analysis(self, analysis_data):
        """
        Aggiorna cache analisi ambiente.
        
        Args:
            analysis_data: Risultato AnalyzeEnvironment (stringa)
        """
        self.cached_environment_analysis = str(analysis_data)
        self.logger.info(f"[MEMORY]  Cache environment aggiornata: {len(self.cached_environment_analysis)} caratteri")


    def set_cache_robot_state(self, state_data):
        """
        Aggiorna cache stato robot.
        
        Args:
            state_data: Dict con stato robot
                {
                    'timestamp': str,
                    'imu': dict,
                    'battery': dict,
                    'position': dict,
                    'sonar': dict,
                    'bumper': dict,
                    'hand_touch': dict,
                    'head_touch': dict
                }
        """
        if isinstance(state_data, dict):
            self.cached_robot_state = state_data
            self.logger.info(f"[MEMORY]  Cache robot_state aggiornata: {state_data.get('timestamp', 'N/A')}")
        else:
            self.logger.info(f"[MEMORY]  Errore: robot_state deve essere dict, ricevuto {type(state_data)}")


    def set_cache_last_used_tools(self, tools_list):
        """
        Aggiorna cache ultimi tool usati.
        
        Args:
            tools_list: Lista nomi tool (es: ["AnalyzeEnvironment", "Walking"])
        """
        self.cached_last_used_tools = tools_list if isinstance(tools_list, list) else [tools_list]
        self.logger.info(f"[MEMORY]  Cache last_tools aggiornata: {len(self.cached_last_used_tools)} tool")
    


    def set_cache_pending_tools(self, tools_info: dict):
        """
        Salva tools in pending per retry mechanism.
        
        Args:
            tools_info: Dict tools_info da tool_control()
        """
        self.cached_pending_tools = {
            "tools_info": tools_info,
            "retry_count": self.cached_pending_tools.get("retry_count", 0) + 1 if self.cached_pending_tools else 0,
            "timestamp": datetime.now().isoformat()
        }
        self.logger.info(f"[MEMORY] Cache pending_tools: {len(tools_info)} tools, retry #{self.cached_pending_tools['retry_count']}")



    def get_cached_data(self, selected_data="all"):
        """
        Recupera dati dalla cache.
        
        Args:
            selected_data: Tipo dato da recuperare
                - "user_info": dict con nome, cognome, altezza, peso, patologie, intolleranze
                - "environment": stringa con analisi ambiente
                - "robot_state": dict con timestamp, imu, battery, position, sonar, bumper, hand_touch, head_touch
                - "last_tools": lista tool usati
                - "all": dict con tutti i dati (default)
        
        Returns:
            Dato richiesto o dict completo
        """
        if selected_data == "user_info":
            return self.cached_user_info
        
        elif selected_data == "environment":
            return self.cached_environment_analysis
        
        elif selected_data == "robot_state":
            return self.cached_robot_state
    
        if selected_data == "pending_tools":
            return self.cached_pending_tools
    
        elif selected_data == "last_tools":
            return self.cached_last_used_tools
        
        elif selected_data == "all":
            return {
                "user_info": self.cached_user_info,
                "environment": self.cached_environment_analysis,
                "robot_state": getattr(self, 'cached_robot_state', {}),
                "last_tools": self.cached_last_used_tools,
                "pending_tools": self.cached_pending_tools
            }
        else:
            raise ValueError(f"selected_data '{selected_data}' non valido. Usa: user_info, environment, robot_state, last_tools, pending_tools, all")



    def clear_cache(self, cache_type="all"):
        """
        Svuota cache specifica o tutta.
        
        Args:
            cache_type: Tipo cache da svuotare
                - "user_info": Solo dati utente
                - "environment": Solo ambiente
                - "robot_state": Solo stato robot
                - "last_tools": Solo tool usati
                - "all": Tutta la cache (default)
        """
        if cache_type in ["user_info", "all"]:
            self.cached_user_info = {
                "nome": None,
                "cognome": None,
                "altezza": None,
                "peso": None,
                "patologie": [],
                "intolleranze": [],
                "registrato": None,
                "test_svolti": [],
            }
            self.logger.info(f"[MEMORY]  Cache user_info svuotata")
        
        if cache_type in ["environment", "all"]:
            self.cached_environment_analysis = ""
            self.logger.info(f"[MEMORY]  Cache environment svuotata")
        
        if cache_type in ["robot_state", "all"]:
            self.cached_robot_state = {}
            self.logger.info(f"[MEMORY]  Cache robot_state svuotata")

        if cache_type in ["pending_tools", "all"]:
            self.cached_pending_tools = None
            self.logger.info("[MEMORY] Cache pending_tools svuotata")
        
        if cache_type in ["last_tools", "all"]:
            self.cached_last_used_tools = None
            self.logger.info(f"[MEMORY]  Cache last_tools svuotata")
      



    def get_recent_tools(self, max_age_seconds: int = 120) -> List[Dict]:
        """
        Ritorna tool eseguiti recentemente
        
        Args:
            max_age_seconds: Età massima in secondi (default 120)
        
        Returns:
            Lista tool con info (tool_name, args, age, result_preview)
        """
        recent = []
        
        for episode in reversed(self.episodic_memory):
            if episode.get("type") != "tool_execution":
                continue
            
            timestamp_str = episode.get("timestamp", "")
            
            try:
                timestamp = datetime.fromisoformat(timestamp_str)
                age = (datetime.now() - timestamp).total_seconds()
                
                if age <= max_age_seconds:
                    recent.append({
                        "tool_name": episode.get("tool_name"),
                        "tool_args": episode.get("tool_args"),
                        "age_seconds": int(age),
                        "result_preview": episode.get("tool_result", "")[:100]
                    })
            except:
                pass
        
        return recent
    


    # ========================================
    # SIMILARITÀ
    # ========================================
    
    def calculate_similarity(self, text1: str, text2: str) -> float:
        """
        Calcola similarità tra due testi
        
        Args:
            text1, text2: Testi da confrontare
        
        Returns:
            Score 0.0-1.0 (1.0 = identici)
        """
        if self.similarity_method == SimilarityMethod.JACCARD:
            return self.jaccard_similarity(text1, text2)
        elif self.similarity_method == SimilarityMethod.COSINE_EMBEDDING:
            return self.cosine_similarity(text1, text2)
        elif self.similarity_method == SimilarityMethod.LEVENSHTEIN:
            return self.levenshtein_similarity(text1, text2)
        else:
            return self.jaccard_similarity(text1, text2)
    
    def jaccard_similarity(self, text1: str, text2: str) -> float:
        """Jaccard similarity su word set"""
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        intersection = words1 & words2
        union = words1 | words2
        
        return len(intersection) / len(union) if union else 0.0
    
    def cosine_similarity(self, text1: str, text2: str) -> float:
        """Cosine similarity su embeddings (richiede embedding_model)"""
        try:
            emb1 = self.get_embedding(text1)
            emb2 = self.get_embedding(text2)
            
            dot = np.dot(emb1, emb2)
            norm1 = np.linalg.norm(emb1)
            norm2 = np.linalg.norm(emb2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            similarity = dot / (norm1 * norm2)
            return max(0.0, min(1.0, (similarity + 1) / 2))
        
        except Exception:
            # Fallback a Jaccard
            return self.jaccard_similarity(text1, text2)
    
    def levenshtein_similarity(self, text1: str, text2: str) -> float:
        """Levenshtein distance normalizzato"""
        distance = self.levenshtein_distance(text1.lower(), text2.lower())
        max_len = max(len(text1), len(text2))
        
        return 1.0 - (distance / max_len) if max_len > 0 else 1.0
    
    def levenshtein_distance(self, s1: str, s2: str) -> int:
        """Calcola Levenshtein distance tra due stringhe"""
        if len(s1) < len(s2):
            return self.levenshtein_distance(s2, s1)
        
        if len(s2) == 0:
            return len(s1)
        
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        
        return previous_row[-1]
    
    def get_embedding(self, text: str) -> np.ndarray:
        """Ottiene embedding con cache (richiede self.embedding_model)"""
        if text in self.embedding_cache:
            return self.embedding_cache[text]
        
        if self.embedding_model is None:
            raise ValueError("Embedding model not initialized")
        
        try:
            if hasattr(self.embedding_model, 'encode'):
                embedding = self.embedding_model.encode(text)
            else:
                embedding = self.embedding_model.embed_query(text)
            
            embedding_array = np.array(embedding)
            self.embedding_cache[text] = embedding_array
            
            return embedding_array
        
        except Exception as e:
            raise RuntimeError(f"Embedding generation failed: {e}")
