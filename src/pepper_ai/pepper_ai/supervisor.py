#!/usr/bin/env python3
"""
Supervisor.py - MODALITÀ BLOCCANTE per Test + Registrazione
"""

import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer, GoalResponse, CancelResponse
from std_msgs.msg import String
from qi_unipa_2_interfaces.msg import TestData, UserData
from pepper_ai_interfaces.action import ExecuteTest, RegisterUser
from qi_unipa_2_interfaces.action import Talking, Browsing
from rclpy.action import ActionClient
import json
import time
import threading
from datetime import datetime
import os
from langchain_neo4j import Neo4jGraph


class Supervisor(Node):
    
    def __init__(self):
        super().__init__('supervisor')

        # Neo4j setup
        os.environ["NEO4J_URI"] = "bolt://127.0.0.1:7687"
        os.environ["NEO4J_USERNAME"] = "neo4j"
        os.environ["NEO4J_PASSWORD"] = "12345678"
        
        self.logger = self.get_logger()
        try:
            self.graph = Neo4jGraph()
            self.neo4j_available = True
            self.logger.info(" Neo4j connesso")
        except:
            self.neo4j_available = False
            self.graph = None
        
        self.declare_parameter('mock_mode', False)
        self.mock_mode = self.get_parameter('mock_mode').value
        
        # ========== STATE ==========
        self.current_test = None
        self.test_active = False
        self.registration_active = False  #  NUOVO per registrazione
        self.current_goal_handle = None
        
        #  VARIABILI per loop bloccante test
        self.test_data_received = None
        self.test_data_lock = threading.Lock()
        
        #  VARIABILI per loop bloccante registrazione
        self.user_data_received = None
        self.user_data_lock = threading.Lock()
        self.user_data_event = threading.Event()

        
        # ========== TEST DATA DICTS ==========
        #  DICT MiniCog
        self.minicog_data = {
            'parte2_score': None,
            'parte2_ore': None,
            'parte2_minuti': None,
            'parte3_score': None,
            'parte4_score': None,
            'parte4_selezionate': None,
            'parte4_corrette': None,
            'parte4_sbagliate': None,
            'punteggio_totale': None,
            'stato': None,
            'timestamp': None,
        }
        
        #  DICT MUST
        self.must_data = {
            'parte1_score': None,
            'parte1_bmi': None,
            'parte1_peso': None,
            'parte1_altezza': None,
            'parte1_stato': None,
            'parte2_score': None,
            'parte2_stato': None,
            'parte3_score': None,
            'parte3_stato': None,
            'punteggio_totale': None,
            'bmi': None,
            'rischio': None,
            'stato_bmi': None, #Stringa che assumerà il valore: Sottopeso, Normopeso, Sovrappeso oppure Obeso
            'stato_nutrizionale': None,
            'soggetto_obeso': None,
            'timestamp': None,
        }
        
        #  DICT Mobilità
        self.mobilita_data = {
            'test1_score': None,
            'test1_stato': None,
            'test2_score': None,
            'test2_stato': None,
            'test3_score': None,
            'test3_stato': None,
            'test4_score': None,
            'test4_stato': None,
            'test5_score': None,
            'test5_stato': None,
            'punteggio_totale': None,
            'stato_mobilita': None,
            'timestamp': None,
        }
        

        # Last registered user data
        self.last_registered_user = {
                'nome': "",
                'cognome': "",
                'peso': "",
                'altezza': "",
                'patologie': "",
                'intolleranze': "",
                'timestamp' : ""
            }

        self.supervisor_lock = threading.Lock()

        # Subscriptions
        self.test_data_sub = self.create_subscription(TestData, '/pepper/topics/test_data', self._on_test_data_callback, 10)
        self.user_data_sub = self.create_subscription(UserData, '/pepper/topics/user_data', self._on_user_data_callback, 10)
        self.logger.info(" Subscriptions create")

        self.supervisor_result_pub = self.create_publisher(String, '/pepper/topics/supervisor_result', 10)

        # Action Server
        self.test_action_server = ActionServer(
            self,
            ExecuteTest,
            '/pepper/actions/execute_test',
            execute_callback=self.execute_test_callback,
            goal_callback=self.goal_callback,
            cancel_callback=self.cancel_callback
        )
        self.logger.info(" Action Server '/pepper/actions/execute_test' avviato")

        self.register_user_action = ActionServer(
        self,
        RegisterUser, 
        '/pepper/actions/register_user',
        execute_callback=self.register_user_action_callback,
        goal_callback=lambda goal_request: GoalResponse.ACCEPT,
        cancel_callback=lambda goal_handle: CancelResponse.ACCEPT
        )
        self.logger.info(" Action '/pepper/actions/register_user' avviata")

        # Action clients
        self.talking_client = ActionClient(self, Talking, '/pepper/actions/talking')
        self.browsing_client = ActionClient(self, Browsing, '/pepper/actions/browsing')
        self.logger.info(" Action clients OK")
        
        self.current_browsing_goal_handle = None


        if self.mock_mode:
            self.get_logger().info(f"Nodo supervisor avviato correttamente in modalità MOCK")
        else:
            self.get_logger().info(f"Nodo supervisor avviato correttamente in modalità REALE")





    def goal_callback(self, goal_request):
        self.logger.info(f" Goal: {goal_request.test_type}")
        return GoalResponse.ACCEPT
    
    def cancel_callback(self, goal_handle):
        self.logger.warning(" Cancel richiesto")
        return CancelResponse.ACCEPT



    def execute_test_callback(self, goal_handle):
        test_type = goal_handle.request.test_type
        self.logger.info(f" Richiesta: {test_type}")
        
        #  GESTIONE TEST MEDICI
        self.current_goal_handle = goal_handle
        self.test_active = True
        self.current_test = test_type
        self.test_data_received = None

        test_start_pages = {
            'minicog': 'test_minicog_parte1.html',
            'must': 'test_MUST_parte1.html',
            'mobilita': 'test_mobilita_parte1.html'
        }
    
        if test_type not in test_start_pages:
            self.logger.error(f" Test invalido: {test_type}")
            goal_handle.abort()
            result = ExecuteTest.Result()
            result.success = False
            result.results_json = json.dumps({"error": "Test invalido"})
            return result
         #  MESSAGGIO INIZIALE PRIMA DEL BROWSER
        intro_messages = {
            'minicog': "Bene, iniziamo il test cognitivo. Ti chiederò come prima cosa di ricordare tre parole.",
            'must': "Perfetto, iniziamo il test nutrizionale MUST. Inserisci peso e altezza.",
            'mobilita': "Ottimo, iniziamo il test di mobilità. Tieni in parallelo i piedi e rimani in equilibrio."
        }
        self._supervisor_speak(intro_messages[test_type])
        # Browser
        start_page = test_start_pages[test_type]
        if not self.supervisor_send_browsing_action_sync(start_page):
            self.logger.error(" Browser fallito")
            self.test_active = False
            goal_handle.abort()
            result = ExecuteTest.Result()
            result.success = False
            result.results_json = json.dumps({"error": "Browser fallito"})
            return result
        
        # Feedback iniziale
        feedback = ExecuteTest.Feedback()
        feedback.current_phase = "avviato"
        feedback.progress_percentage = 10
        feedback.status_message = "Test avviato - completa nel browser"
        goal_handle.publish_feedback(feedback)
        
        self.logger.info(f" Attendo dati da form per {test_type}...")
        
        #  LOOP BLOCCANTE con spin_once
        timeout = time.time() + 600  # 10 minuti
        
        while time.time() < timeout and self.test_active:
            rclpy.spin_once(self, timeout_sec=0.1)
            
            with self.test_data_lock:
                if self.test_data_received:
                    msg = self.test_data_received
                    self.test_data_received = None
                    
                    self.logger.info(f" Elaboro: {msg.test_type}")
                    
                    if self.current_test == 'minicog':
                        self.handle_minicog_test(msg)
                    elif self.current_test == 'must':
                        self.handle_must_test(msg)
                    elif self.current_test == 'mobilita':
                        self.handle_mobilita_test(msg)
            
            time.sleep(0.1)
        
        if self.test_active:
            self.logger.warning("⏰ TIMEOUT 10min")
            goal_handle.abort()
            result = ExecuteTest.Result()
            result.success = False
            result.results_json = json.dumps({"error": "Timeout 10min"})
            return result
        
        self.logger.info(" Test completato!")
        final_results = self.get_final_results(self.current_test)
        
        result = ExecuteTest.Result()
        result.success = True
        result.test_type = self.current_test
        result.results_json = json.dumps(final_results)
        result.timestamp = str(datetime.now())
        
        goal_handle.succeed()
        return result



    def register_user_action_callback(self, goal_handle):
        """ REGISTRAZIONE UTENTE - ACTION (stessa logica del service!)"""
        self.logger.info(" Avvio registrazione utente (ACTION)")
        
        self.registration_active = True
        self.user_data_received = None
        
        # Apri pagina (feedback iniziale)
        feedback = RegisterUser.Feedback()
        feedback.status_message = "Apertura pagina registrazione..."
        feedback.progress_percentage = 10.0
        goal_handle.publish_feedback(feedback)
        
        if not self.supervisor_send_browsing_action_sync('registrazione.html'):
            self.logger.error(" Browser fallito")
            result = RegisterUser.Result()
            result.success = False
            result.nome = result.cognome = ""  # ... tutti i campi vuoti
            goal_handle.abort()
            return result
        
        feedback.status_message = "In attesa dati utente..."
        feedback.progress_percentage = 50.0
        goal_handle.publish_feedback(feedback)
        
        #  LOOP
        timeout = time.time() + 300
        while time.time() < timeout and self.registration_active:
            rclpy.spin_once(self, timeout_sec=0.1)
            with self.user_data_lock:
                if self.user_data_received:
                    user_msg = self.user_data_received
                    self.user_data_received = None
                    
                    success = self.handle_user_registration(user_msg)
                    if success:
                        self.registration_active = False
        
        # Risultato (stesso del service)
        result = RegisterUser.Result()
        if self.registration_active:  # Timeout
            result.success = False
        else:
            result.success = True
            result.nome = self.last_registered_user.get('nome', '')
            result.cognome = self.last_registered_user.get('cognome', '')
            result.altezza = str(self.last_registered_user.get('altezza', ''))
            result.peso = str(self.last_registered_user.get('peso', ''))
            result.intolleranze = self.last_registered_user.get('intolleranze', '')
            result.patologie = self.last_registered_user.get('patologie', '')
            result.timestamp = self.last_registered_user.get('timestamp', '')

            
        #self._supervisor_speak("Registrazione completata!")
        goal_handle.succeed()
        return result



    def _on_test_data_callback(self, msg: TestData):
        """Salva messaggio TestData per loop test"""
        self.logger.info(f" TestData: {msg.test_type}")
        with self.test_data_lock:
            self.test_data_received = msg



    def _on_user_data_callback(self, msg: UserData):
        """ Salva messaggio UserData per loop registrazione"""
        self.logger.info(f" UserData: {msg.nome} {msg.cognome}")
        with self.user_data_lock:
            self.user_data_received = msg
            self.logger.info(" Dati utente salvati in user_data_received")



    def handle_user_registration(self, msg: UserData):
        """ Elabora e salva registrazione utente"""
        try:
            # Salva per risultato finale
            self.last_registered_user = {
                'nome': msg.nome,
                'cognome': msg.cognome,
                'peso': msg.peso,
                'altezza': msg.altezza,
                'patologie': msg.patologie,
                'intolleranze': msg.intolleranze,
                'timestamp' : msg.timestamp
            }
            
            # Salva in Neo4j
            if self.neo4j_available:
                self.save_user_to_neo4j(msg)
            
            #self._supervisor_speak(f"Benvenuto {msg.nome} {msg.cognome}!")
            return True
            
        except Exception as e:
            self.logger.error(f"Errore registrazione: {e}")
            return False
            


            
    def save_user_to_neo4j(self, msg: UserData):
        """Aggiorna utente esistente in Neo4j con relazioni a nodi PRE-ESISTENTI"""
        # ️ MAPPA INTERNA
        MAPPA_PATOLOGIE = {
            "mal di gola": "Mal Di Gola",
            "dolori muscolari": "Dolori Muscolari"
        }
        MAPPA_INTOLLERANZE = {
            "glutine": "Glutine",
            "lattosio": "Lattosio"
        }
        
        try:
            # ========================================
            # STEP 1: Rimuovi TUTTE le vecchie relazioni intolleranze e patologie
            # ========================================
            delete_int_query = """
            MATCH (a:Anziano)-[r:AVERE]->(n)
            WHERE n:Intolleranza OR n:Patologia
            DELETE r
            RETURN count(r) as relazioni_patologie_e_intolleranze
            """
            self.graph.query(delete_int_query)
            self.logger.info(f"️ Vecchie patologie ed intolleranze rimosse")
            
            # ========================================
            # STEP 2: Aggiorna dati del nodo Anziano
            # ========================================
            query_anziano = """
            MATCH (a:Anziano)
            SET a.nome= $nome,
                a.cognome= $cognome,
                a.peso = $peso,
                a.altezza = $altezza,
                a.data_registrazione = $timestamp
            RETURN a
            """

            params_anziano = {
                'nome': msg.nome,
                'cognome': msg.cognome,
                'peso': float(msg.peso) if msg.peso else 0.0,
                'altezza': float(msg.altezza) / 100.0 if msg.altezza else 0.0,
                'timestamp': str(datetime.now())
            }
            
            self.graph.query(query_anziano, params=params_anziano)
            self.logger.info(f" Dati utente aggiornati")
            
            # ========================================================================
            # STEP 3: Crea nuove relazioni intolleranze
            # ========================================================================
            if msg.intolleranze and msg.intolleranze.strip() and msg.intolleranze.lower() != "nessuna":
                for i in msg.intolleranze.split(','):
                    nome_norm = i.strip().lower()
                    nome_corretto = MAPPA_INTOLLERANZE.get(nome_norm, i.strip().title())
                    
                    query_intolleranza = """
                    MATCH (a:Anziano)
                    MATCH (i:Intolleranza {nome: $intolleranza_nome})
                    MERGE (a)-[r:AVERE]->(i)
                    RETURN r
                    """
                    params_int = {
                        'intolleranza_nome': nome_corretto
                    }
                    
                    self.graph.query(query_intolleranza, params=params_int)
                    self.logger.info(f" Relazione AVERE (intolleranza) → '{nome_corretto}' creata")
            
            # ========================================================================
            # STEP 4: Crea nuove relazioni patologie
            # ========================================================================
            if msg.patologie and msg.patologie.strip() and msg.patologie.lower() != "nessuna":
                for p in msg.patologie.split(','):
                    nome_norm = p.strip().lower()
                    nome_corretto = MAPPA_PATOLOGIE.get(nome_norm, p.strip().title())
                    
                    query_patologia = """
                    MATCH (a:Anziano)
                    MATCH (p:Patologia {nome: $patologia_nome})
                    MERGE (a)-[r:AVERE]->(p)
                    RETURN r
                    """
                    params_pat = {
                        'patologia_nome': nome_corretto
                    }
                    
                    self.graph.query(query_patologia, params=params_pat)
                    self.logger.info(f" Relazione AVERE (patologia) → '{nome_corretto}' creata")
            
            self.logger.info(f" Neo4j: Aggiornamento {msg.nome} {msg.cognome} completato")
            
        except Exception as e:
            self.logger.error(f" Errore Neo4j: {e}")
            raise


    # =========================================================================
    # HANDLE MINICOG TEST
    # =========================================================================

    def handle_minicog_test(self, msg):
        """Salva dati direttamente nel self.minicog_data dict"""
        test_type = msg.test_type
        
        if test_type == 'minicog_parte1':
            self.minicog_data['timestamp'] = msg.timestamp
            self.publish_feedback("parte1", 20, "Parole presentate")
            
        elif test_type == 'minicog_parte2':
            self.minicog_data['parte2_score'] = msg.minicog_parte2_score
            self.minicog_data['parte2_ore'] = msg.minicog_parte2_ore
            self.minicog_data['parte2_minuti'] = msg.minicog_parte2_minuti
            
            self.logger.info(f"minicog_data: {self.minicog_data}")
            
            if self.minicog_data['parte2_score'] == 7:
                self._supervisor_speak("Bravissimo hai totalizzato 7 punti nel test dell'orologio")
            elif self.minicog_data['parte2_score'] == 3:
                self._supervisor_speak("Bene hai totalizzato 3 punti")
            elif self.minicog_data['parte2_score'] == 0:
                self._supervisor_speak("Non fa niente la prossima volta andrà meglio")
            self.publish_feedback("parte2", 40, "Orologio OK")
            
        elif test_type == 'minicog_parte3':
            self.minicog_data['parte3_score'] = 1 # msg.minicog_parte3_score # Fisso ad uno per il disegno
            self._supervisor_speak("Hai ottenuto un punto per il disegno, adesso ricordati le tre parole.")
            self.publish_feedback("parte3", 70, "Disegno OK")
            
        elif test_type == 'minicog_parte4':
            self.minicog_data['parte4_score'] = msg.minicog_parte4_score
            self.minicog_data['parte4_selezionate'] = msg.minicog_parte4_selezionate
            self.minicog_data['parte4_corrette'] = msg.minicog_parte4_corrette
            self.minicog_data['parte4_sbagliate'] = msg.minicog_parte4_sbagliate
            
            if self.minicog_data['parte4_score'] == 3:
                self._supervisor_speak("Ottimo hai ricordato tutte e tre le parole")
            elif self.minicog_data['parte4_score'] == 2:
                self._supervisor_speak("Bene hai ricordato due parole")
            elif self.minicog_data['parte4_score'] == 1:
                self._supervisor_speak("Hai ricordato una parola")
            elif self.minicog_data['parte4_score'] == 0:
                self._supervisor_speak("Non ti preoccupare la prossima volta andrà meglio")
            
            #  CALCOLA TOTALE E STATO NEL DICT
            self.minicog_data['punteggio_totale'] = (
                (self.minicog_data['parte2_score'] or 0) +
                (self.minicog_data['parte3_score'] or 0) +
                (self.minicog_data['parte4_score'] or 0)
            )
            
            if self.minicog_data['punteggio_totale'] >= 10:
                self.minicog_data['stato'] = "alto"
            elif self.minicog_data['punteggio_totale'] >= 5:
                self.minicog_data['stato'] = "medio"
            else:
                self.minicog_data['stato'] = "basso"
            

            self.logger.info(f"minicog_data FINALE: {self.minicog_data}")
            
            self._supervisor_speak(f"Bene il test cognitivo è finito! Hai totalizzato {self.minicog_data['punteggio_totale']}/15")
            
            #  SALVA IN NEO4J USANDO IL DICT
            self.supervisor_update_neo4j_cognitive_test('minicog')
            self.test_active = False



    def handle_must_test(self, msg):
        """Salva dati direttamente nel self.must_data dict"""
        test_type = msg.test_type
        
        if test_type == 'must_parte1':
            self.must_data['parte1_score'] = msg.must_parte1_score
            self.must_data['parte1_bmi'] = msg.must_parte1_bmi
            self.must_data['parte1_peso'] = msg.must_parte1_peso
            self.must_data['parte1_altezza'] = msg.must_parte1_altezza
            self.must_data['timestamp'] = msg.timestamp

            
            #  CALCOLA stato_bmi dal BMI
            bmi = float(self.must_data['parte1_bmi'])

            self.must_data['bmi'] = bmi #valore numerico BMI

            if bmi < 18.5:
                self.must_data['stato_bmi'] = "Sottopeso"
                self.must_data['parte1_score'] = 1
            elif 18.5 <= bmi < 25:
                self.must_data['stato_bmi'] = "Normopeso"
                self.must_data['parte1_score'] = 0
            elif 25 <= bmi < 30:
                self.must_data['stato_bmi'] = "Sovrappeso"
                self.must_data['parte1_score'] = 1
            else:
                self.must_data['stato_bmi'] = "Obeso"
                self.must_data['parte1_score'] = 2
            
            self.must_data['parte1_stato'] = self.must_data['stato_bmi']  # Sinonimo
            
            self.logger.info(f"must_data: {self.must_data}")
            
            self._supervisor_speak(f"Il tuo indice di massa corporea è: {bmi:.1f} - {self.must_data['stato_bmi']}")
            self.publish_feedback("parte1", 33, "BMI calcolato")
            
        elif test_type == 'must_parte2':
            self.must_data['parte2_score'] = msg.must_parte2_score
            self.must_data['parte2_stato'] = msg.must_parte2_stato
            
            self.logger.info(f"must_data: {self.must_data}")
            
            self._supervisor_speak(f"Riguardo alla perdita peso hai aggiunto {self.must_data['parte2_score']} pt")
            self.publish_feedback("parte2", 66, "Perdita peso OK")
            
        elif test_type == 'must_parte3':
            self.must_data['parte3_score'] = msg.must_parte3_score
            self.must_data['parte3_stato'] = msg.must_parte3_stato
            
            #  CALCOLA TOTALE NEL DICT
            self.must_data['punteggio_totale'] = (
                (self.must_data['parte1_score'] or 0) +
                (self.must_data['parte2_score'] or 0) +
                (self.must_data['parte3_score'] or 0)
            )
            
            #  CALCOLA STATO NUTIZIONALE NEL DICT
            if self.must_data['punteggio_totale'] >= 5:
                self.must_data['stato_nutrizionale'] = "Malnutrito"
                self.must_data['rischio'] = "alto"
                self._supervisor_speak("Sei MALNUTRITO")
            elif self.must_data['punteggio_totale'] >= 3:
                self.must_data['stato_nutrizionale'] = "Rischio malnutrizione"
                self.must_data['rischio'] = "medio"
                self._supervisor_speak("Sei a rischio malnutrizione")
            elif self.must_data['punteggio_totale'] == 2:
                self.must_data['stato_nutrizionale'] = "Basso rischio"
                self.must_data['rischio'] = "basso"
                self._supervisor_speak("Sei a basso rischio malnutrizione")
            else:
                self.must_data['stato_nutrizionale'] = "Ben nutrito"
                self.must_data['rischio'] = "basso"
                self._supervisor_speak("Sei ben nutrito")

            self.must_data['soggetto_obeso'] = (self.must_data['stato_bmi'] == 'Obeso') # Se il soggetto è obeso=> diventa True

            self.logger.info(f"must_data FINALE: {self.must_data}")

            
            self._supervisor_speak(f"Il test MUST è finito!")
            
            #  SALVA IN NEO4J USANDO IL DICT
            self.supervisor_update_neo4j_nutritional_test('must')
            self.test_active = False



    # =========================================================================
    # HANDLE MOBILITA TEST
    # =========================================================================

    def handle_mobilita_test(self, msg):
        """Salva dati direttamente nel self.mobilita_data dict"""
        test_type = msg.test_type
        
        if test_type == 'mobilita_test1':
            self.mobilita_data['test1_score'] = msg.mobilita_test1_score
            self.mobilita_data['test1_stato'] = msg.mobilita_test1_stato
            self.mobilita_data['timestamp'] = msg.timestamp
            self._supervisor_speak(f"Hai totalizzato {self.mobilita_data['test1_score']} punti nell'equilibrio dei piedi affiancati")
            
        elif test_type == 'mobilita_test2':
            self.mobilita_data['test2_score'] = msg.mobilita_test2_score
            self.mobilita_data['test2_stato'] = msg.mobilita_test2_stato
            self._supervisor_speak(f"Hai totalizzato {self.mobilita_data['test2_score']} punti nell'equilibrio dei piedi sfalsati")
            
        elif test_type == 'mobilita_test3':
            self.mobilita_data['test3_score'] = msg.mobilita_test3_score
            self.mobilita_data['test3_stato'] = msg.mobilita_test3_stato
            self._supervisor_speak(f"Hai totalizzato {self.mobilita_data['test3_score']} punti nell'Equilibrio tallone-punta")
            
        elif test_type == 'mobilita_test4':
            self.mobilita_data['test4_score'] = msg.mobilita_test4_score
            self.mobilita_data['test4_stato'] = msg.mobilita_test4_stato
            self._supervisor_speak(f"Hai totalizzato {self.mobilita_data['test4_score']} punti nella Camminata di 4 metri")
            
        elif test_type == 'mobilita_test5':
            self.mobilita_data['test5_score'] = msg.mobilita_test5_score
            self.mobilita_data['test5_stato'] = msg.mobilita_test5_stato
            self._supervisor_speak(f"Hai totalizzato {self.mobilita_data['test5_score']} punti nel sollevamento da sedia")
            
        elif test_type == 'mobilita_complete':
            #  CALCOLA TOTALE NEL DICT
            self.mobilita_data['punteggio_totale'] = (
                (self.mobilita_data['test1_score'] or 0) +
                (self.mobilita_data['test2_score'] or 0) +
                (self.mobilita_data['test3_score'] or 0) +
                (self.mobilita_data['test4_score'] or 0) +
                (self.mobilita_data['test5_score'] or 0)
            )
            
            #  CALCOLA STATO NEL DICT
            if self.mobilita_data['punteggio_totale'] >= 11:
                self.mobilita_data['stato_mobilita'] = "alto"
            elif self.mobilita_data['punteggio_totale'] >= 7:
                self.mobilita_data['stato_mobilita'] = "medio"
            else:
                self.mobilita_data['stato_mobilita'] = "basso"
            
            self.logger.info(f"mobilita_data FINALE: {self.mobilita_data}")
            
            self._supervisor_speak(f"Il tuo punteggio totale è: {self.mobilita_data['punteggio_totale']} su 13")
            
            #  SALVA IN NEO4J USANDO IL DICT
            self.supervisor_update_neo4j_mobility_test('mobilita')
            self.test_active = False




    # =========================================================================
    # UPDATE NEO4J - USA IL DICT
    # =========================================================================
    def supervisor_update_neo4j_cognitive_test(self, test_name: str):
        """ Aggiorna Neo4j usando self.minicog_data dict + PERMETTERE via livelloCognitivo CUMULATIVO"""
        if not self.neo4j_available or not self.graph:
            self.get_logger().warning("️ Neo4j non disponibile")
            return False
        
        try:
            timestamp = datetime.now().strftime("%Y-%m-%d")
            punteggio = self.minicog_data['punteggio_totale']
            stato = self.minicog_data['stato']  # "alto" | "medio" | "basso"
            
            stato_display = stato.capitalize()
            self.get_logger().info(
                f" TestCognitivo: Punteggio={punteggio}/15, Stato={stato_display}"
            )
            
            # --------------------------------------------------
            # 1) Aggiorna TestCognitivo
            # --------------------------------------------------
            query_test = """
            MATCH (a:Anziano)
            MATCH (a)-[:SVOLGERE]->(t:TestCognitivo)
            SET t.data = $data,
                t.punteggio = $punteggio,
                t.risultato = $stato
            RETURN t.punteggio as salvato
            """
            result = self.graph.query(
                query_test,
                params={"data": timestamp, "punteggio": int(punteggio), "stato": stato}
            )
            
            if not result or result[0]['salvato'] != punteggio:
                self.get_logger().error(" Errore TestCognitivo")
                return False
            
            # --------------------------------------------------
            # 2) Aggiorna StatoCognitivo
            # --------------------------------------------------
            query_stato = """
            MATCH (a:Anziano)-[:SVOLGERE]->(t:TestCognitivo)-[:DETERMINARE]->(s:StatoCognitivo)
            SET s.stato = $stato
            RETURN s.stato AS nuovo_stato
            """
            res_stato = self.graph.query(query_stato, params={"stato": stato})
            if res_stato:
                self.get_logger().info(f" StatoCognitivo: {res_stato[0]['nuovo_stato']}")
            
            # --------------------------------------------------
            # 3) ️ Rimuovi TUTTE le relazioni PERMETTERE
            # --------------------------------------------------
            delete_rel_query = """
            MATCH (a:Anziano)-[:SVOLGERE]->(t:TestCognitivo)-[:DETERMINARE]->(s:StatoCognitivo)
            MATCH (s)-[r:PERMETTERE]->(:Attività)
            DELETE r;
            """
            self.graph.query(delete_rel_query)
            self.get_logger().info("️ Relazioni PERMETTERE rimosse")
            
            # --------------------------------------------------
            # 4️⃣  Ricrea PERMETTERE CUMULATIVO (alto/medio/basso)
            # --------------------------------------------------
            if stato == "alto":
                # TUTTE: alto + medio + basso
                query_cognitiva = """
                MATCH (a:Anziano)-[:SVOLGERE]->(t:TestCognitivo)-[:DETERMINARE]->(s:StatoCognitivo)
                MATCH (att:Attività)
                WHERE att.livelloCognitivo IN ['alto', 'medio', 'basso']
                MERGE (s)-[:PERMETTERE]->(att)
                RETURN count(att) AS collegate
                """
            elif stato == "medio":
                # medio + basso
                query_cognitiva = """
                MATCH (a:Anziano)-[:SVOLGERE]->(t:TestCognitivo)-[:DETERMINARE]->(s:StatoCognitivo)
                MATCH (att:Attività)
                WHERE att.livelloCognitivo IN ['medio', 'basso']
                MERGE (s)-[:PERMETTERE]->(att)
                RETURN count(att) AS collegate
                """
            else:  # "basso"
                # SOLO basso
                query_cognitiva = """
                MATCH (a:Anziano)-[:SVOLGERE]->(t:TestCognitivo)-[:DETERMINARE]->(s:StatoCognitivo)
                MATCH (att:Attività {livelloCognitivo: 'basso'})
                MERGE (s)-[:PERMETTERE]->(att)
                RETURN count(att) AS collegate
                """
            
            result_cognitiva = self.graph.query(query_cognitiva)
            num_collegate = result_cognitiva[0]['collegate'] if result_cognitiva else 0
            
            self.get_logger().info(
                f" PERMETTERE '{stato_display}' (CUMULATIVO): "
                f"{num_collegate} Attività cognitive"
            )
            
            return True
        
        except Exception as e:
            self.get_logger().error(f" Errore cognitivo: {e}")
            return False





    def supervisor_update_neo4j_nutritional_test(self, test_name: str):
        """ Aggiorna Neo4j usando self.must_data dict + controlla sempre quale ricette sono disponibili"""
        if not self.neo4j_available or not self.graph:
            self.get_logger().warning("️ Neo4j non disponibile")
            return False
        
        try:
            timestamp = datetime.now().strftime("%Y-%m-%d")
            punteggio = self.must_data['punteggio_totale']
            stato_nutrizionale = self.must_data['stato_nutrizionale']
            stato_bmi = self.must_data['stato_bmi']
            bmi=self.must_data['bmi']
            rischio=self.must_data['rischio']
            obeso=self.must_data['soggetto_obeso']
            
            
            self.get_logger().info(
                f" TestNutrizionale: Punteggio={punteggio}, "
                f"StatoNutr={stato_nutrizionale}, BMI={stato_bmi}"
            )
            
            # --------------------------------------------------
            # 1) Aggiorna TestNutrizionale
            # --------------------------------------------------
            query_test = """
            MATCH (a:Anziano)
            MATCH (a)-[:SVOLGERE]->(t:TestNutrizionale)
            SET t.rischio = $rischio,
                t.data = $data,
                t.punteggio = $punteggio
            RETURN t.punteggio as salvato
            """
            result = self.graph.query(query_test, params={
                "punteggio": punteggio, "data": timestamp, 
                "rischio": rischio 
            })
            
            if not result or result[0]['salvato'] != punteggio:
                self.get_logger().error(" Errore TestNutrizionale")
                return False
            
            # --------------------------------------------------
            # 2) Aggiorna StatoNutrizionale
            # --------------------------------------------------
            query_stato = """
            MATCH (a:Anziano)-[:SVOLGERE]->(t:TestNutrizionale)-[:DETERMINARE]->(s:StatoNutrizionale)
            SET s.rischio = $rischio,
                s.bmi = $bmi,
                s.obeso = $obeso
            RETURN s.stato AS nuovo_stato
            """
            self.graph.query(query_stato, params={
                "rischio": rischio, "bmi": bmi, "obeso": obeso
            })
            
            # --------------------------------------------------
            # 3️⃣ SEMPRE: Rimuovi TUTTE le relazioni PERMETTERE
            # --------------------------------------------------
            delete_rel_query = """
            MATCH (a:Anziano)-[:SVOLGERE]->(t:TestNutrizionale)-[:DETERMINARE]->(s:StatoNutrizionale)
            MATCH (s)-[r:PERMETTERE]->(:Ricetta)
            DELETE r
            """
            self.graph.query(delete_rel_query)
            self.get_logger().info("️ TUTTE relazioni PERMETTERE rimosse")
            
            # --------------------------------------------------
            # 4️⃣ Ricrea PERMETTERE in base a BMI
            # --------------------------------------------------
            if stato_bmi == "Obeso":
                # SOLO ricette adattaPerObesi
                query_ricrea = """
                MATCH (a:Anziano)-[:SVOLGERE]->(t:TestNutrizionale)-[:DETERMINARE]->(s:StatoNutrizionale)
                MATCH (r:Ricetta {adattaPerObesi: true})
                MERGE (s)-[:PERMETTERE]->(r)
                RETURN count(r) AS collegate
                """
                result_ricrea = self.graph.query(query_ricrea)
                num_collegate = result_ricrea[0]['collegate'] if result_ricrea else 0
                self.get_logger().info(f" OBESE: {num_collegate} ricette adattaPerObesi")
            else:
                # TUTTE le ricette (per soggetto non obeso)
                query_ricrea = """
                MATCH (a:Anziano)-[:SVOLGERE]->(t:TestNutrizionale)-[:DETERMINARE]->(s:StatoNutrizionale)
                MATCH (r:Ricetta)
                MERGE (s)-[:PERMETTERE]->(r)
                RETURN count(r) AS collegate
                """
                result_ricrea = self.graph.query(query_ricrea)
                num_collegate = result_ricrea[0]['collegate'] if result_ricrea else 0
                self.get_logger().info(f" NON-OBESE: {num_collegate} ricette standard")
            
            return True
        
        except Exception as e:
            self.get_logger().error(f" Errore: {e}")
            return False




    def supervisor_update_neo4j_mobility_test(self, test_name: str):
        """ Aggiorna Neo4j usando self.mobilita_data dict + PERMETTERE via livelloMobilita CUMULATIVO"""
        if not self.neo4j_available or not self.graph:
            self.get_logger().warning("️ Neo4j non disponibile")
            return False
        
        try:
            timestamp = datetime.now().strftime("%Y-%m-%d")
            punteggio = self.mobilita_data['punteggio_totale']
            stato = self.mobilita_data['stato_mobilita']  # "alto" | "medio" | "basso"

            
            self.get_logger().info(
                f" TestMobilità: Punteggio={punteggio}/13, Stato={stato}"
            )
            
            # 1 TestMobilità + StatoMobilità
            query_test = """
            MATCH (a:Anziano)-[:SVOLGERE]->(t:TestMobilità)
            SET t.punteggio = $punteggio, t.data = $data, t.risultato = $stato
            RETURN t.punteggio as salvato
            """
            #Nel nodo testMobilità  il livello si chiama 'risultato' non  'stato'

            self.graph.query(query_test, params={"punteggio": punteggio, "data": timestamp, "stato": stato}) 
            query_stato = """
            MATCH (a:Anziano)-[:SVOLGERE]->(t:TestMobilità)-[:DETERMINARE]->(s:StatoMobilità)
            SET s.stato = $stato
            """
            self.graph.query(query_stato, params={"stato": stato})
            
            # 2 Rimuovi TUTTE
            delete_rel_query = """
            MATCH (a:Anziano)-[:SVOLGERE]->(t:TestMobilità)-[:DETERMINARE]->(s:StatoMobilità)
            MATCH (s)-[r:PERMETTERE]->(n)
            DELETE r
            """
            self.graph.query(delete_rel_query)
            self.get_logger().info("️ TUTTE relazioni PERMETTERE rimosse (TestMobilità)")
            
            # 3  CUMULATIVO per AttivitàFisica
            if stato == "alto":
                query_fisica = """
                MATCH (a:Anziano)-[:SVOLGERE]->(t:TestMobilità)-[:DETERMINARE]->(s:StatoMobilità)
                MATCH (af:AttivitàFisica)
                WHERE af.livelloMobilita IN ['alto', 'medio', 'basso']
                MERGE (s)-[:PERMETTERE]->(af)
                RETURN count(af) AS collegate
                """
            elif stato == "medio":
                query_fisica = """
                MATCH (a:Anziano)-[:SVOLGERE]->(t:TestMobilità)-[:DETERMINARE]->(s:StatoMobilità)
                MATCH (af:AttivitàFisica)
                WHERE af.livelloMobilita IN ['medio', 'basso']
                MERGE (s)-[:PERMETTERE]->(af)
                RETURN count(af) AS collegate
                """
            else:  # "basso"
                query_fisica = """
                MATCH (a:Anziano)-[:SVOLGERE]->(t:TestMobilità)-[:DETERMINARE]->(s:StatoMobilità)
                MATCH (af:AttivitàFisica {livelloMobilita: 'basso'})
                MERGE (s)-[:PERMETTERE]->(af)
                RETURN count(af) AS collegate
                """
            
            # 4  CUMULATIVO per Attività
            if stato == "alto":
                query_attivita = """
                MATCH (a:Anziano)-[:SVOLGERE]->(t:TestMobilità)-[:DETERMINARE]->(s:StatoMobilità)
                MATCH (att:Attività)
                WHERE att.livelloMobilita IN ['alto', 'medio', 'basso']
                MERGE (s)-[:PERMETTERE]->(att)
                RETURN count(att) AS collegate
                """
            elif stato == "medio":
                query_attivita = """
                MATCH (a:Anziano)-[:SVOLGERE]->(t:TestMobilità)-[:DETERMINARE]->(s:StatoMobilità)
                MATCH (att:Attività)
                WHERE att.livelloMobilita IN ['medio', 'basso']
                MERGE (s)-[:PERMETTERE]->(att)
                RETURN count(att) AS collegate
                """
            else:  # "basso"
                query_attivita = """
                MATCH (a:Anziano)-[:SVOLGERE]->(t:TestMobilità)-[:DETERMINARE]->(s:StatoMobilità)
                MATCH (att:Attività {livelloMobilita: 'basso'})
                MERGE (s)-[:PERMETTERE]->(att)
                RETURN count(att) AS collegate
                """
            
            result_fisica = self.graph.query(query_fisica)
            result_attivita = self.graph.query(query_attivita)
            
            
            return True
        
        except Exception as e:
            self.get_logger().error(f" Errore su query di inserimento per test mobilità: {e}")
            return False




    def get_final_results(self, test_type):
        """ Risultati con punteggio formattato corretto"""
        if test_type == "minicog":
            punteggio = self.minicog_data.get('punteggio_totale', 0)
            return {
                "test_type": "minicog",
                "punteggio_totale": f"{punteggio}/15",
                "punteggio_num": punteggio,
                "punteggio_max": 15,
                "stato": self.minicog_data.get('stato', 'Sconosciuto'),
                "parte2_score": self.minicog_data.get('parte2_score'),
                "parte3_score": self.minicog_data.get('parte3_score'), 
                "parte4_score": self.minicog_data.get('parte4_score')
            }
        elif test_type == "must":
            punteggio = self.must_data.get('punteggio_totale', 0)
            return {
                "test_type": "must",
                "punteggio_totale": f"{punteggio}/6",  #  MUST = 6!
                "punteggio_num": punteggio,
                "punteggio_max": 6,
                "stato": self.must_data.get('stato_nutrizionale', 'Sconosciuto'),
                "stato_bmi": self.must_data.get('stato_bmi'),
                "soggetto_obeso": self.must_data.get('soggetto_obeso', False),
                "parte1_score": self.must_data.get('parte1_score'),
                "parte2_score": self.must_data.get('parte2_score'),
                "parte3_score": self.must_data.get('parte3_score')
            }
        elif test_type == "mobilita":
            punteggio = self.mobilita_data.get('punteggio_totale', 0)
            return {
                "test_type": "mobilita",
                "punteggio_totale": f"{punteggio}/12",
                "punteggio_num": punteggio,
                "punteggio_max": 12,
                "stato": self.mobilita_data.get('stato_mobilita', 'Sconosciuto')
            }
        return {
            "test_type": test_type, 
            "punteggio_totale": "0/N/A", 
            "stato": "Sconosciuto"
        }





    def publish_feedback(self, phase, progress, message):
        if self.current_goal_handle:
            feedback = ExecuteTest.Feedback()
            feedback.current_phase = phase
            feedback.progress_percentage = progress
            feedback.status_message = message
            self.current_goal_handle.publish_feedback(feedback)

    def supervisor_send_browsing_action_sync(self, html_page, timeout_sec=180):
        if not self.browsing_client.wait_for_server(timeout_sec=10): 
            return False
        goal = Browsing.Goal(html_page=html_page, use_tablet=False)
        send_goal_future = self.browsing_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_goal_future, timeout_sec=10)
        goal_handle = send_goal_future.result()
        return goal_handle.accepted if goal_handle else False

    def _supervisor_speak(self, text):
        if self.mock_mode:
            print(f" {text}")
            time.sleep(1)
            return
        self.logger.info(f" INIZIO SPEAK: '{text}'")
        self._supervisor_send_talking_action_sync(text)
        self.logger.info(f" FINE SPEAK:")


    def _supervisor_send_talking_action_sync(self, text):
        if not self.talking_client.wait_for_server(timeout_sec=5): 
            return False
        goal = Talking.Goal(message=text)
        send_goal_future = self.talking_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_goal_future, timeout_sec=10)
        goal_handle = send_goal_future.result()
        if not goal_handle or not goal_handle.accepted: 
            return False
        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future, timeout_sec=30)
        return result_future.result().result.talking_complete if result_future.done() else False




def main(args=None):
    rclpy.init(args=args)
    supervisor = Supervisor()
    try:
        rclpy.spin(supervisor)
    except KeyboardInterrupt:
        pass
    finally:
        supervisor.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
