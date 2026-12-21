# Ansible Container Automation

Automates runtime monitoring setup and idempotent package verification across both running Docker containers (`hotel-backend` and `hotel-frontend`).

## Files

| File | Purpose |
| :--- | :--- |
| `ansible.cfg` | Local defaults (inventory path, no retry files, clean timeouts) |
| `inventory.ini` | Targets `hotel-backend` (PHP 8.4 Alpine) and `hotel-frontend` (Nginx Alpine) via `community.docker.docker` |
| `requirements.yml` | Required Ansible collections (`community.docker`, `community.general`) |
| `install_monitoring.yml` | Idempotently bootstraps Python 3 if missing, installs `curl`, `htop`, and `procps`, deploys `/usr/local/bin/container-status.sh`, and verifies live API health |

## Run on AWS EC2 (or any host with Docker + Ansible)

1. Make sure both containers are running and healthy:
   ```bash
   cd ~/hotel-model
   docker compose up -d --build
   docker compose ps
   ```

2. Install Ansible and required collections (Ubuntu 24.04):
   ```bash
   sudo apt update
   sudo apt install -y ansible
   ansible-galaxy collection install -r ansible/requirements.yml
   ```

3. Run the playbook (first run installs missing tools):
   ```bash
   cd ~/hotel-model/ansible
   ansible-playbook -i inventory.ini install_monitoring.yml
   ```

4. Prove idempotency (second run reports `changed=0, failed=0` on both containers):
   ```bash
   ansible-playbook -i inventory.ini install_monitoring.yml
   ```

5. Optional: run the deployed status script inside either container:
   ```bash
   docker exec hotel-backend /usr/local/bin/container-status.sh
   docker exec hotel-frontend /usr/local/bin/container-status.sh
   ```
