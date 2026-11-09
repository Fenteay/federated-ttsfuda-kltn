"""
Federated Learning + TT-SFUDA for Lung Segmentation.

Architecture:
- Windows Host: Flower SuperLink + ServerApp + ServerExec
- 3 Clients: Shenzhen (eval-only), JSRT, Montgomery (both training)
- Each client runs TT-SFUDA locally on target domain
- Server aggregates adapted models via FedAvg

Main modules:
- server_app: Flower ServerApp (aggregation strategy)
- client_app: Flower ClientApp (TT-SFUDA runner)
- runner: Orchestrate TT-SFUDA subprocess
- config: Configuration loaders
- checkpoints: Checkpoint I/O utilities
- evaluation: Evaluate global model on test sets
"""

__version__ = "0.1.0"
