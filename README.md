# IRS-RL: Reinforcement Learning-Based Automated Incident Response System

> A deep reinforcement learning framework for autonomous cybersecurity incident 
> response, built on RecurrentPPO (LSTM) and trained in a simulated school 
> network environment.

---

## 📌 Overview

IRS-RL is a research project developed at the **International School, Vietnam National 
University, Hanoi** (April 2026). It presents an autonomous Blue Team agent capable 
of detecting, investigating, and remediating host compromises in a partially observable 
network environment — without relying on static, rule-based playbooks.

The system models incident response as a **Partially Observable Markov Decision 
Process (POMDP)** and trains a **RecurrentPPO** agent with LSTM memory to handle 
noisy SIEM alerts and stochastic adversarial behavior, outperforming conventional 
Security Orchestration, Automation, and Response (SOAR) baselines.

---

## 🧠 Key Features

- **RecurrentPPO + LSTM** — Temporal memory enables cross-step reasoning under 
  partial observability (15% SIEM false-positive rate)
- **Investigate-then-Restore protocol** — Agent learns to verify alerts before 
  executing disruptive remediation actions
- **Asset-weighted reward shaping** — Critical infrastructure (File Server, Web 
  Server) is prioritized automatically via weighted penalty signals
- **Stochastic Red adversary** — Kill-chain spread model with lateral movement and 
  server-targeting behavior
- **Real-time dashboard** — Live visualization of network state, SIEM alerts, and 
  agent decisions per timestep
- **Static Playbook baseline** — Rule-based SOAR agent included for direct 
  performance comparison

---

## 🏗️ System Architecture

The system follows a **perception–decision–action** closed loop:
