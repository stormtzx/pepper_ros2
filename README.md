# Pepper ROS 2 – Modular Robotic Architecture with Agentic AI

**A modular ROS 2 framework for Pepper integrating robotic capabilities, LLM-based autonomous agents, multimodal perception, natural language interaction and runtime task planning.**

## Overview

This project presents a modular software architecture designed to extend the capabilities of **Pepper (SoftBank Robotics)** through ROS 2 and modern AI technologies.

The framework bridges the gap between natural language understanding and embodied robotic actions, enabling a robot to interpret user requests, retrieve contextual information, dynamically plan tasks and orchestrate heterogeneous robotic capabilities through intelligent agents.

Rather than relying on a monolithic AI application, the architecture is built around two independent but interoperable layers:

- **Low-Level Execution Layer:** provides a ROS 2 abstraction of Pepper's native capabilities, exposing hardware functionalities through standardized, typed interfaces.
- **High-Level Deliberative Layer:** implements an agent-based AI architecture that uses Large Language Models (LLMs), specialized AI models and a structured knowledge base to reason, plan and coordinate robotic actions at runtime.

The two layers communicate through explicitly defined ROS 2 interfaces, ensuring modularity, loose coupling and independent evolution.


### Origins and Evolution

This package originates from the original `qi_unipa` project developed at the University of Palermo (UniPa).

The original implementation served as a conceptual and functional starting point for the development of `qi_unipa_2`. However, the package has undergone an extensive refactoring and architectural redesign, involving substantial changes to its internal organization, software structure, interfaces, and implementation.

As a result, `qi_unipa_2` should be considered a substantially re-engineered implementation rather than a direct continuation or simple modification of the original codebase.

The original project is acknowledged here as the starting point of this development:

- **Original project:** [qi_unipa – University of Palermo](https://github.com/ale-gia/MHARA_Unipa)


## System Architecture

### 1. Low-Level Execution Layer – `qi_unipa_2`

The low-level layer provides a ROS 2 interface to Pepper's native functionalities, encapsulating the underlying NAOqi framework and exposing robotic capabilities as independent ROS 2 nodes.

Its purpose is to make Pepper's hardware capabilities accessible through standardized communication mechanisms, without requiring upper-level applications to interact directly with NAOqi.

The layer includes specialized nodes for:

- **Vision:** camera acquisition, visual perception and object/person tracking.
- **Movement:** locomotion and navigation-related operations.
- **Audio:** audio acquisition and processing.
- **Speech:** speech-related functionalities.
- **Server:** communication and supporting services.
- **Reference:** access to robot reference information and configurations.
- **Sensor:** acquisition and publication of robot sensor data.

Communication is implemented through ROS 2 Topics, Services and Actions, selected according to the nature of each operation.

A dedicated interface package, `qi_unipa_2_interfaces`, defines the messages, services and actions shared across the execution layer and external applications.

**Independent usability**

The low-level package is designed to operate independently of the AI architecture. It can be launched and used as a standalone ROS 2 robotic interface, allowing developers to access Pepper's capabilities through standard ROS 2 communication mechanisms without deploying the high-level AI system.

This makes it suitable as a reusable robotic execution layer for other ROS 2 applications, including applications developed independently of this project.

### 2. High-Level Deliberative Layer – `pepper_ai`

The high-level layer introduces an agent-based AI architecture responsible for interpreting user requests, reasoning about the available context, planning actions and orchestrating robotic capabilities.

Its central component is an LLM-based agent following the **ReAct (Reasoning + Acting) paradigm**.

Instead of generating predefined action sequences, the agent dynamically determines which tools to invoke, evaluates their outputs and adapts its execution strategy according to the information collected at runtime.

The deliberative layer includes:

- **Main AI Agent:** interprets natural language requests, performs runtime planning and orchestrates the available tools.
- **Toolset:** exposes robotic capabilities and information-processing operations as structured, callable tools.
- **Specialized AI Models:** dedicated LLM/VLM components handle specific tasks such as natural-language-to-structured-command conversion, visual interpretation and knowledge graph queries.
- **LLM Manager:** centralizes the configuration, instantiation and management of specialized AI models.
- **Supervisor:** executes structured, multi-step workflows requiring deterministic procedural control.
- **Memory and Cache:** maintains contextual information and operational data to improve consistency and avoid redundant operations.
- **Knowledge Graph:** uses Neo4j to represent structured information about users, activities, constraints and contextual relationships.

The agent coordinates these components through a tool-based reasoning loop, transforming high-level intentions into grounded and executable robotic operations.

### 3. Agent-Based Architecture and Extensibility

A central design principle of this project is the separation between general-purpose reasoning and specialized capabilities.

The AI layer is not implemented as a single monolithic model responsible for every operation. Instead, the main agent acts as a deliberative orchestrator, delegating specific tasks to specialized models and tools.

This approach provides several opportunities for extension and evolution:

- **Tool extensibility:** new robotic capabilities, services and information-processing functions can be integrated by exposing them through additional tools.
- **Specialized agent/model integration:** dedicated LLM or VLM components can be introduced, replaced or independently optimized for specific tasks.
- **Model independence:** the underlying AI models can evolve independently of the robotic execution infrastructure, provided their integration contracts are maintained.
- **Dynamic task composition:** the main agent can combine existing capabilities in different sequences, generating new behaviors without requiring every possible task to be explicitly programmed beforehand.
- **Knowledge expansion:** the Neo4j knowledge graph can be extended with additional entities, relationships, constraints and domain-specific information.

This architecture makes the high-level intelligence an evolvable software layer rather than a fixed component tied to a particular robotic implementation.

### 4. Separation of Concerns and Hardware Portability

The communication between the deliberative and execution layers is mediated by a dedicated controller adapter (`qi_unipa_2_controller`).

This component centralizes the ROS 2 clients and isolates hardware-dependent operations from the reasoning and orchestration logic.

As a result, the high-level AI system does not directly depend on Pepper's NAOqi implementation or on the internal structure of the low-level nodes.

The architecture therefore supports two complementary forms of independence:

- The low-level execution layer can be used without the AI layer.
- The high-level deliberative layer can be modified, extended or replaced independently, as long as the ROS 2 interface contracts required by the controller are preserved.

Furthermore, the same architectural principle opens the possibility of adapting the deliberative system to different robotic platforms by replacing the hardware-specific controller and providing the corresponding execution capabilities.

### 5. Mock Execution and Testing

Both architectural layers support mock execution modes.

These modes allow the system to reproduce valid ROS 2 communication flows and test the deliberative pipeline without requiring continuous access to the physical robot.

The mock architecture supports:

- Testing agent reasoning and tool orchestration.
- Debugging multi-step execution flows.
- Inspecting tool invocations and their outputs.
- Testing contextual memory and cache invalidation.
- Evaluating language-to-action workflows.
- Experimenting with AI components independently of the physical hardware.

This approach improves development efficiency, reproducibility and observability.

## Technology Stack

| Area | Technologies |
|---|---|
| Robotics Middleware | ROS 2 Humble |
| Robot Platform | Pepper – SoftBank Robotics |
| Hardware Framework | NAOqi |
| Programming Language | Python |
| AI Orchestration | LangChain / LangGraph |
| Main AI Models | Anthropic Claude |
| Specialized Models | LLM / VLM |
| Knowledge Representation | Neo4j Knowledge Graph |
| Communication | ROS 2 Topics, Services and Actions |
| Operating System | Ubuntu 22.04 |

## Project Goals

The project explores an architecture for intelligent robotic systems capable of:

- Translating natural language requests into executable robotic behaviors.
- Performing runtime planning under incomplete or changing information.
- Coordinating perception, movement, communication and knowledge retrieval.
- Integrating persistent contextual knowledge into decision-making.
- Dynamically composing heterogeneous capabilities through AI agents.
- Supporting modular development, independent component evolution and hardware portability.

Although Pepper and socially assistive robotics provide the main implementation and validation scenario, the proposed architecture is intended to be applicable to broader service robotics and Human–Robot Interaction contexts.

## Research and Development

This project was developed as part of a Master's Degree thesis in Computer Engineering:

**"Techniques and Models for Engineering Intelligent Systems Capable of Planning under Partial Information"**

University of Palermo – Department of Engineering  
Academic Year 2024–2025

The implementation and experimental validation include both real-world execution on Pepper and mock-based testing of the complete deliberative pipeline.

---

*The project is intended as a modular and extensible foundation for research and development in ROS 2 robotics, agentic AI and intelligent human–robot interaction.*




----------------------------------------------------------------------------------------

# Pepper ROS 2 – Architettura Robotica Modulare con Intelligenza Artificiale Agentica

**Framework modulare basato su ROS 2 per Pepper, che integra funzionalità robotiche, agenti autonomi basati su LLM, percezione multimodale, interazione in linguaggio naturale e pianificazione dinamica delle attività.**

## Panoramica del progetto

Il progetto presenta un'architettura software modulare progettata per estendere le capacità del robot **Pepper (SoftBank Robotics)** attraverso ROS 2 e le più recenti tecnologie di intelligenza artificiale.

Il framework mette in comunicazione la comprensione del linguaggio naturale con le capacità operative del robot, consentendo di interpretare richieste dell'utente, recuperare informazioni contestuali, pianificare dinamicamente attività e orchestrare diverse funzionalità robotiche attraverso agenti intelligenti.

Anziché affidarsi a un'unica applicazione AI monolitica, l'architettura si basa su due livelli indipendenti ma interoperabili:

- **Livello esecutivo (Low Level):** fornisce un'astrazione ROS 2 delle funzionalità native di Pepper, esponendo le capacità hardware attraverso interfacce standardizzate e tipizzate.
- **Livello deliberativo (High Level):** implementa un'architettura di intelligenza artificiale basata su agenti, che utilizza Large Language Models (LLM), modelli AI specializzati e una base di conoscenza strutturata per ragionare, pianificare e coordinare le azioni robotiche durante l'esecuzione.

I due livelli comunicano attraverso interfacce ROS 2 esplicitamente definite, garantendo modularità, basso accoppiamento e possibilità di evoluzione indipendente.


### Origini ed evoluzione

Questo pacchetto trae origine dal progetto iniziale `qi_unipa`, sviluppato presso l'Università degli Studi di Palermo (UniPa).

L'implementazione originale ha costituito il punto di partenza concettuale e funzionale per lo sviluppo di `qi_unipa_2`. Tuttavia, il pacchetto è stato oggetto di un profondo lavoro di refactoring e di una riprogettazione architetturale, che ha comportato modifiche sostanziali all'organizzazione interna, alla struttura del software, alle interfacce e all'implementazione.

Di conseguenza, `qi_unipa_2` va considerato come un'implementazione sostanzialmente riprogettata, piuttosto che come una diretta continuazione o una semplice modifica della base di codice originale.

Il progetto originale viene qui riconosciuto come punto di partenza di questo sviluppo:

- **Progetto originale:** [qi_unipa – Università degli Studi di Palermo](https://github.com/ale-gia/MHARA_Unipa)


## Architettura del sistema

### 1. Livello esecutivo – `qi_unipa_2`

Il livello inferiore fornisce un'interfaccia ROS 2 alle funzionalità native di Pepper, incapsulando il framework NAOqi sottostante ed esponendo le capacità del robot attraverso nodi ROS 2 indipendenti.

Il suo obiettivo è rendere le funzionalità hardware di Pepper accessibili mediante meccanismi di comunicazione standardizzati, senza richiedere ai livelli applicativi superiori di interagire direttamente con NAOqi.

Il livello comprende nodi specializzati per:

- **Visione:** acquisizione delle immagini, percezione visiva e tracking di oggetti e persone.
- **Movimento:** locomozione e operazioni legate alla navigazione.
- **Audio:** acquisizione e gestione dei flussi audio.
- **Speech:** funzionalità relative alla gestione del parlato.
- **Server:** comunicazione e servizi di supporto.
- **Reference:** accesso alle informazioni e alle configurazioni di riferimento del robot.
- **Sensor:** acquisizione e pubblicazione dei dati provenienti dai sensori.

La comunicazione è implementata attraverso ROS 2 Topics, Services e Actions, selezionati in funzione della natura delle singole operazioni.

Un package dedicato alle interfacce, `qi_unipa_2_interfaces`, definisce i messaggi, i servizi e le action condivisi tra i nodi del livello esecutivo e le applicazioni esterne.

**Utilizzo indipendente**

Il livello esecutivo è progettato per funzionare autonomamente rispetto all'architettura di intelligenza artificiale.

Può essere compilato, avviato e utilizzato come interfaccia robotica ROS 2 indipendente, consentendo agli sviluppatori di accedere alle funzionalità di Pepper attraverso i normali meccanismi di comunicazione ROS 2, senza dover installare o avviare il sistema AI.

Questa caratteristica lo rende potenzialmente riutilizzabile come livello esecutivo per altre applicazioni ROS 2, anche sviluppate indipendentemente da questo progetto.

### 2. Livello deliberativo – `pepper_ai`

Il livello superiore introduce un'architettura di intelligenza artificiale basata su agenti, responsabile dell'interpretazione delle richieste dell'utente, del ragionamento sul contesto disponibile, della pianificazione delle attività e dell'orchestrazione delle funzionalità robotiche.

Il componente centrale è un agente basato su LLM che segue il paradigma **ReAct (Reasoning + Acting)**.

Anziché generare sequenze di azioni completamente predefinite, l'agente determina dinamicamente quali strumenti utilizzare, ne valuta i risultati e adatta la propria strategia operativa sulla base delle informazioni raccolte durante l'esecuzione.

Il livello deliberativo comprende:

- **Agente principale:** interpreta le richieste in linguaggio naturale, pianifica dinamicamente le attività e coordina gli strumenti disponibili.
- **Toolset:** espone funzionalità robotiche e operazioni di elaborazione delle informazioni sotto forma di strumenti strutturati e invocabili.
- **Modelli AI specializzati:** componenti LLM/VLM dedicati gestiscono attività specifiche, come la conversione da linguaggio naturale a comandi strutturati, l'interpretazione visiva e le interrogazioni alla knowledge graph.
- **LLM Manager:** centralizza la configurazione, l'istanziamento e la gestione dei modelli di intelligenza artificiale specializzati.
- **Supervisor:** gestisce workflow strutturati e multi-step che richiedono un controllo procedurale deterministico.
- **Memory e Cache:** mantengono informazioni contestuali e dati operativi, migliorando la coerenza delle decisioni e riducendo le operazioni ridondanti.
- **Knowledge Graph:** utilizza Neo4j per rappresentare informazioni strutturate relative agli utenti, alle attività, ai vincoli e alle relazioni contestuali.

L'agente coordina questi componenti attraverso un ciclo di ragionamento e invocazione degli strumenti, trasformando intenzioni di alto livello in operazioni robotiche concrete ed eseguibili.

### 3. Architettura agentica e possibilità di estensione

Uno dei principi progettuali fondamentali è la separazione tra capacità di ragionamento generali e funzionalità specializzate.

Il livello AI non è implementato come un unico modello monolitico responsabile di ogni operazione. L'agente principale svolge invece il ruolo di orchestratore deliberativo, delegando attività specifiche a modelli e strumenti specializzati.

Questo approccio offre numerose possibilità di estensione ed evoluzione:

- **Estensione dei tool:** nuove funzionalità robotiche, servizi e operazioni di elaborazione delle informazioni possono essere integrate esponendole attraverso nuovi strumenti.
- **Integrazione di modelli specializzati:** è possibile introdurre, sostituire o ottimizzare indipendentemente componenti LLM e VLM dedicati a specifiche attività.
- **Indipendenza dai modelli:** i modelli AI sottostanti possono evolvere indipendentemente dall'infrastruttura esecutiva del robot, purché vengano mantenuti i rispettivi contratti di integrazione.
- **Composizione dinamica delle attività:** l'agente principale può combinare le funzionalità disponibili secondo sequenze differenti, generando nuovi comportamenti senza dover programmare esplicitamente ogni possibile attività.
- **Espansione della conoscenza:** la knowledge graph basata su Neo4j può essere ampliata con nuove entità, relazioni, vincoli e informazioni specifiche del dominio applicativo.

Questa architettura rende il livello di intelligenza artificiale un componente software evolutivo, anziché una componente rigida e vincolata a una particolare implementazione robotica.

### 4. Separazione delle responsabilità e portabilità hardware

La comunicazione tra il livello deliberativo e quello esecutivo è mediata da un adattatore dedicato: `qi_unipa_2_controller`.

Questo componente centralizza i client ROS 2 e isola le operazioni dipendenti dall'hardware dalla logica di ragionamento e orchestrazione.

Di conseguenza, il sistema AI non dipende direttamente dall'implementazione NAOqi di Pepper né dalla struttura interna dei nodi del livello inferiore.

L'architettura garantisce quindi due forme complementari di indipendenza:

- Il livello esecutivo può essere utilizzato senza il livello di intelligenza artificiale.
- Il livello deliberativo può essere modificato, esteso o sostituito indipendentemente, purché vengano rispettati i contratti delle interfacce ROS 2 richieste dal controller.

Inoltre, lo stesso principio architetturale apre la possibilità di adattare il sistema deliberativo a piattaforme robotiche differenti, sostituendo il controller specifico dell'hardware e fornendo le corrispondenti funzionalità esecutive.

### 5. Modalità mock e testing

Entrambi i livelli architetturali supportano modalità di esecuzione mock.

Queste modalità consentono di riprodurre flussi di comunicazione ROS 2 e testare la pipeline deliberativa senza richiedere necessariamente l'accesso continuativo al robot fisico.

L'architettura mock permette di:

- Testare il ragionamento degli agenti e l'orchestrazione dei tool.
- Eseguire il debugging dei flussi operativi multi-step.
- Analizzare le invocazioni degli strumenti e i relativi risultati.
- Testare la memoria contestuale e i meccanismi di invalidazione della cache.
- Verificare i processi di conversione dal linguaggio naturale alle azioni.
- Sperimentare i componenti AI indipendentemente dall'hardware fisico.

Questo approccio migliora l'efficienza dello sviluppo, la riproducibilità dei test e l'osservabilità del sistema.

## Stack tecnologico

| Ambito | Tecnologie |
|---|---|
| Middleware robotico | ROS 2 Humble |
| Piattaforma robotica | Pepper – SoftBank Robotics |
| Framework hardware | NAOqi |
| Linguaggio di programmazione | Python |
| Orchestrazione AI | LangChain / LangGraph |
| Modelli AI principali | Anthropic Claude |
| Modelli specializzati | LLM / VLM |
| Rappresentazione della conoscenza | Neo4j Knowledge Graph |
| Comunicazione | ROS 2 Topics, Services e Actions |
| Sistema operativo | Ubuntu 22.04 |

## Obiettivi del progetto

Il progetto esplora un'architettura per sistemi robotici intelligenti in grado di:

- Tradurre richieste in linguaggio naturale in comportamenti robotici eseguibili.
- Effettuare pianificazione dinamica durante l'esecuzione, anche in presenza di informazioni incomplete o variabili.
- Coordinare capacità eterogenee di percezione, movimento, comunicazione e recupero della conoscenza.
- Integrare informazioni contestuali persistenti nei processi decisionali.
- Comporre dinamicamente funzionalità differenti attraverso agenti di intelligenza artificiale.
- Supportare uno sviluppo modulare, l'evoluzione indipendente dei componenti e la portabilità tra piattaforme hardware.

Sebbene Pepper e la robotica socialmente assistiva rappresentino il principale scenario di implementazione e validazione, l'architettura proposta è concepita per poter essere applicata anche ad altri contesti di robotica di servizio e Human–Robot Interaction.

## Ricerca e sviluppo

Il progetto è stato sviluppato nell'ambito di una tesi di laurea magistrale in Ingegneria Informatica:

**"Tecniche e modelli per l'ingegnerizzazione di sistemi intelligenti capaci di pianificare in condizioni di informazione parziale"**

Università degli Studi di Palermo – Dipartimento di Ingegneria  
Anno accademico 2024–2025

L'implementazione e la validazione sperimentale comprendono sia l'esecuzione su Pepper fisico sia test in modalità mock dell'intera pipeline deliberativa.

---

*Il progetto si propone come base modulare ed estensibile per attività di ricerca e sviluppo nell'ambito della robotica ROS 2, dell'intelligenza artificiale agentica e dell'interazione intelligente uomo-robot.*