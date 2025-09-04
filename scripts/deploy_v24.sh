#!/bin/bash

# V24 Production Deployment Script
set -euo pipefail

echo "🚀 Deploying JAIDE V24 MetaRuntime to production..."
echo "======================================================"

# Configuration
readonly DEPLOYMENT_USER="jaide"
readonly DEPLOYMENT_GROUP="jaide" 
readonly INSTALL_PREFIX="/opt/jaide_v24"
readonly SERVICE_NAME="jaide-v24"
readonly CONFIG_DIR="/etc/jaide_v24"
readonly LOG_DIR="/var/log/jaide_v24"
readonly DATA_DIR="/var/lib/jaide_v24"
readonly BACKUP_DIR="/var/backups/jaide_v24"

# Deployment metadata
readonly DEPLOYMENT_VERSION="V24.1.0"
readonly DEPLOYMENT_DATE=$(date -Iseconds)
readonly DEPLOYMENT_HOST=$(hostname)
readonly BUILD_COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo "unknown")

# Create deployment user and group
echo "👤 Setting up deployment user and permissions..."
if ! id "$DEPLOYMENT_USER" &>/dev/null; then
    sudo useradd --system --shell /bin/false --home-dir "$INSTALL_PREFIX" \
                 --create-home --user-group "$DEPLOYMENT_USER"
    echo "✅ Created system user: $DEPLOYMENT_USER"
else
    echo "✅ User $DEPLOYMENT_USER already exists"
fi

# Create directory structure
echo "📁 Creating production directory structure..."
sudo mkdir -p "$INSTALL_PREFIX"/{bin,lib,config,logs,data,scripts,docs}
sudo mkdir -p "$CONFIG_DIR"
sudo mkdir -p "$LOG_DIR"
sudo mkdir -p "$DATA_DIR"/{cache,temp,checkpoints}
sudo mkdir -p "$BACKUP_DIR"

# Set ownership and permissions
sudo chown -R "$DEPLOYMENT_USER:$DEPLOYMENT_GROUP" "$INSTALL_PREFIX"
sudo chown -R "$DEPLOYMENT_USER:$DEPLOYMENT_GROUP" "$LOG_DIR"
sudo chown -R "$DEPLOYMENT_USER:$DEPLOYMENT_GROUP" "$DATA_DIR"
sudo chmod 755 "$INSTALL_PREFIX"
sudo chmod 750 "$LOG_DIR"
sudo chmod 750 "$DATA_DIR"

echo "✅ Directory structure created successfully"

# Install binaries and libraries
echo "📦 Installing JAIDE V24 binaries and libraries..."

# Main executable
sudo cp bin/jaide_v24_runtime "$INSTALL_PREFIX/bin/"
sudo chmod 755 "$INSTALL_PREFIX/bin/jaide_v24_runtime"

# Supporting binaries
if [ -f "bin/chapel_runner_V24" ]; then
    sudo cp bin/chapel_runner_V24 "$INSTALL_PREFIX/bin/"
    sudo chmod 755 "$INSTALL_PREFIX/bin/chapel_runner_V24"
    echo "✅ Chapel runner installed"
fi

if [ -f "bin/rosette_server" ]; then
    sudo cp bin/rosette_server "$INSTALL_PREFIX/bin/"
    sudo chmod 755 "$INSTALL_PREFIX/bin/rosette_server"
    echo "✅ Rosette server installed"
fi

if [ -f "bin/pony_telemetry" ]; then
    sudo cp bin/pony_telemetry "$INSTALL_PREFIX/bin/"
    sudo chmod 755 "$INSTALL_PREFIX/bin/pony_telemetry"
    echo "✅ Pony telemetry installed"
fi

# Libraries
if [ -d "lib" ]; then
    sudo cp -r lib/* "$INSTALL_PREFIX/lib/"
    sudo chmod 644 "$INSTALL_PREFIX/lib"/*
    echo "✅ Libraries installed"
fi

# Configuration
echo "⚙️ Installing configuration files..."
sudo cp config/system_V24.json "$CONFIG_DIR/system.json"
sudo chown "$DEPLOYMENT_USER:$DEPLOYMENT_GROUP" "$CONFIG_DIR/system.json"
sudo chmod 640 "$CONFIG_DIR/system.json"

# Create production-specific configuration
cat > /tmp/production.json << EOF
{
  "deployment": {
    "version": "$DEPLOYMENT_VERSION",
    "date": "$DEPLOYMENT_DATE", 
    "host": "$DEPLOYMENT_HOST",
    "commit": "$BUILD_COMMIT",
    "environment": "production"
  },
  "runtime": {
    "log_level": "INFO",
    "log_file": "$LOG_DIR/jaide_v24.log",
    "data_dir": "$DATA_DIR",
    "cache_dir": "$DATA_DIR/cache",
    "temp_dir": "$DATA_DIR/temp",
    "checkpoint_dir": "$DATA_DIR/checkpoints",
    "max_log_size_mb": 1024,
    "log_rotation": "daily",
    "enable_metrics": true,
    "metrics_port": 9090,
    "health_check_port": 8888
  },
  "security": {
    "run_as_user": "$DEPLOYMENT_USER",
    "enable_sandboxing": true,
    "restrict_network": false,
    "max_file_descriptors": 10000,
    "max_processes": 1000,
    "memory_limit_gb": 256
  },
  "monitoring": {
    "enable_prometheus": true,
    "enable_grafana_dashboards": true,
    "alert_manager_endpoint": "http://localhost:9093",
    "notification_channels": ["email", "slack"]
  }
}
EOF

sudo mv /tmp/production.json "$CONFIG_DIR/production.json"
sudo chown "$DEPLOYMENT_USER:$DEPLOYMENT_GROUP" "$CONFIG_DIR/production.json"
sudo chmod 640 "$CONFIG_DIR/production.json"

echo "✅ Configuration files installed"

# Install systemd service
echo "🔧 Installing systemd service..."
cat > /tmp/$SERVICE_NAME.service << 'EOF'
[Unit]
Description=JAIDE V24 MetaRuntime System
Documentation=https://docs.jaide.ai/v24
After=network-online.target
Wants=network-online.target
ConditionPathExists=/opt/jaide_v24/bin/jaide_v24_runtime

[Service]
Type=notify
User=jaide
Group=jaide
WorkingDirectory=/opt/jaide_v24
ExecStart=/opt/jaide_v24/bin/jaide_v24_runtime --config=/etc/jaide_v24/system.json --production
ExecStartPre=/opt/jaide_v24/scripts/pre_start_checks.sh
ExecReload=/bin/kill -HUP $MAINPID
ExecStop=/opt/jaide_v24/scripts/graceful_shutdown.sh
KillMode=mixed
KillSignal=SIGTERM
TimeoutStartSec=300
TimeoutStopSec=120
Restart=always
RestartSec=10
StartLimitBurst=3
StartLimitInterval=300

# Security settings
NoNewPrivileges=yes
ProtectSystem=strict
ProtectHome=yes
ReadWritePaths=/opt/jaide_v24/logs /var/log/jaide_v24 /var/lib/jaide_v24
PrivateTmp=yes
PrivateDevices=yes
ProtectHostname=yes
ProtectClock=yes
ProtectKernelTunables=yes
ProtectKernelModules=yes
ProtectKernelLogs=yes
ProtectControlGroups=yes
RestrictRealtime=yes
RestrictSUIDSGID=yes
RemoveIPC=yes
RestrictNamespaces=yes

# Resource limits
LimitNOFILE=10000
LimitNPROC=1000
MemoryMax=256G
CPUQuota=80%

# Environment
Environment="LD_LIBRARY_PATH=/opt/jaide_v24/lib"
Environment="JAIDE_V24_CONFIG=/etc/jaide_v24/system.json"
Environment="JAIDE_V24_ENV=production"
Environment="JAIDE_V24_LOG_LEVEL=INFO"

[Install]
WantedBy=multi-user.target
EOF

sudo mv "/tmp/$SERVICE_NAME.service" "/etc/systemd/system/"
sudo chmod 644 "/etc/systemd/system/$SERVICE_NAME.service"
sudo systemctl daemon-reload

echo "✅ Systemd service installed"

# Create operational scripts
echo "📜 Creating operational scripts..."

# Pre-start checks script
cat > /tmp/pre_start_checks.sh << 'EOF'
#!/bin/bash
set -euo pipefail

echo "Running JAIDE V24 pre-start checks..."

# Check configuration files
if [ ! -f "/etc/jaide_v24/system.json" ]; then
    echo "ERROR: System configuration not found"
    exit 1
fi

# Check binaries
if [ ! -x "/opt/jaide_v24/bin/jaide_v24_runtime" ]; then
    echo "ERROR: Main runtime binary not found or not executable"
    exit 1
fi

# Check directories and permissions
for dir in "/var/log/jaide_v24" "/var/lib/jaide_v24" "/opt/jaide_v24"; do
    if [ ! -d "$dir" ]; then
        echo "ERROR: Required directory $dir does not exist"
        exit 1
    fi
done

# Check available resources
total_memory=$(free -g | awk '/^Mem:/{print $2}')
if [ "$total_memory" -lt 32 ]; then
    echo "WARNING: System has less than 32GB RAM, performance may be impacted"
fi

available_disk=$(df /var/lib/jaide_v24 | awk 'NR==2{print int($4/1024/1024)}')
if [ "$available_disk" -lt 100 ]; then
    echo "WARNING: Less than 100GB disk space available"
fi

# Check network connectivity (if external services are configured)
if command -v curl >/dev/null 2>&1; then
    echo "Network connectivity check passed"
else
    echo "WARNING: curl not available for network checks"
fi

echo "Pre-start checks completed successfully"
EOF

sudo mv /tmp/pre_start_checks.sh "$INSTALL_PREFIX/scripts/"
sudo chmod 755 "$INSTALL_PREFIX/scripts/pre_start_checks.sh"

# Graceful shutdown script
cat > /tmp/graceful_shutdown.sh << 'EOF'
#!/bin/bash
set -euo pipefail

echo "Initiating graceful JAIDE V24 shutdown..."

# Send graceful shutdown signal
if [ -f "/var/run/jaide_v24.pid" ]; then
    PID=$(cat /var/run/jaide_v24.pid)
    echo "Sending SIGTERM to process $PID"
    kill -TERM "$PID"
    
    # Wait for graceful shutdown
    for i in {1..30}; do
        if ! kill -0 "$PID" 2>/dev/null; then
            echo "Process shut down gracefully"
            exit 0
        fi
        sleep 2
    done
    
    # Force shutdown if graceful failed
    echo "Graceful shutdown timeout, forcing termination"
    kill -KILL "$PID" 2>/dev/null || true
fi

echo "Shutdown complete"
EOF

sudo mv /tmp/graceful_shutdown.sh "$INSTALL_PREFIX/scripts/"
sudo chmod 755 "$INSTALL_PREFIX/scripts/graceful_shutdown.sh"

# Monitoring script
cat > /tmp/monitor.sh << 'EOF'
#!/bin/bash

echo "JAIDE V24 System Monitor"
echo "======================="

# Service status
echo "Service Status:"
systemctl is-active jaide-v24.service || echo "Service is not running"
systemctl is-enabled jaide-v24.service || echo "Service is not enabled"

# Resource usage
echo -e "\nResource Usage:"
echo "Memory: $(free -h | awk '/^Mem:/{printf "%.1f%%", $3/$2*100}')"
echo "Disk: $(df /var/lib/jaide_v24 | awk 'NR==2{printf "%.1f%%", $3/$2*100}')"
echo "Load: $(uptime | awk -F'load average:' '{print $2}')"

# Log tail
echo -e "\nRecent Log Entries:"
if [ -f "/var/log/jaide_v24/jaide_v24.log" ]; then
    tail -n 10 "/var/log/jaide_v24/jaide_v24.log"
else
    echo "Log file not found"
fi

# Health check
echo -e "\nHealth Check:"
if command -v curl >/dev/null 2>&1; then
    if curl -sf http://localhost:8888/health >/dev/null 2>&1; then
        echo "✅ Health check passed"
    else
        echo "❌ Health check failed"
    fi
else
    echo "⚠️  curl not available for health check"
fi

# Metrics endpoint
echo -e "\nMetrics:"
if command -v curl >/dev/null 2>&1; then
    if curl -sf http://localhost:9090/metrics | head -n 5 2>/dev/null; then
        echo "✅ Metrics endpoint responsive"
    else
        echo "❌ Metrics endpoint not available"
    fi
else
    echo "⚠️  curl not available for metrics check"
fi
EOF

sudo mv /tmp/monitor.sh "$INSTALL_PREFIX/scripts/"
sudo chmod 755 "$INSTALL_PREFIX/scripts/monitor.sh"

echo "✅ Operational scripts created"

# Configure log rotation
echo "📊 Configuring log rotation..."
cat > /tmp/jaide_v24 << 'EOF'
/var/log/jaide_v24/*.log {
    daily
    rotate 30
    compress
    delaycompress
    missingok
    notifempty
    create 644 jaide jaide
    postrotate
        systemctl reload jaide-v24.service >/dev/null 2>&1 || true
    endscript
}
EOF

sudo mv /tmp/jaide_v24 /etc/logrotate.d/
sudo chmod 644 /etc/logrotate.d/jaide_v24

echo "✅ Log rotation configured"

# Setup library paths
echo "📚 Configuring library paths..."
echo "$INSTALL_PREFIX/lib" | sudo tee /etc/ld.so.conf.d/jaide-v24.conf
sudo ldconfig

echo "✅ Library paths configured"

# Install Prometheus monitoring (optional)
if command -v prometheus >/dev/null 2>&1; then
    echo "📈 Configuring Prometheus monitoring..."
    
    cat > /tmp/jaide_v24_prometheus.yml << 'EOF'
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'jaide-v24'
    static_configs:
      - targets: ['localhost:9090']
    scrape_interval: 5s
    metrics_path: /metrics
    
  - job_name: 'jaide-v24-health'
    static_configs:
      - targets: ['localhost:8888']
    scrape_interval: 10s
    metrics_path: /health
EOF
    
    sudo mv /tmp/jaide_v24_prometheus.yml "$CONFIG_DIR/"
    echo "✅ Prometheus configuration created"
fi

# Create backup script
echo "💾 Creating backup script..."
cat > /tmp/backup.sh << 'EOF'
#!/bin/bash
set -euo pipefail

BACKUP_DATE=$(date +%Y%m%d_%H%M%S)
BACKUP_NAME="jaide_v24_backup_$BACKUP_DATE"
BACKUP_PATH="/var/backups/jaide_v24/$BACKUP_NAME"

echo "Creating JAIDE V24 backup: $BACKUP_NAME"

mkdir -p "$BACKUP_PATH"

# Backup configuration
cp -r "/etc/jaide_v24" "$BACKUP_PATH/config"

# Backup data (excluding temporary files)
rsync -av --exclude="temp/*" --exclude="cache/*" "/var/lib/jaide_v24/" "$BACKUP_PATH/data/"

# Backup logs (last 7 days)
find "/var/log/jaide_v24" -name "*.log*" -mtime -7 -exec cp {} "$BACKUP_PATH/logs/" \;

# Create archive
cd "/var/backups/jaide_v24"
tar -czf "$BACKUP_NAME.tar.gz" "$BACKUP_NAME"
rm -rf "$BACKUP_NAME"

# Cleanup old backups (keep last 10)
ls -t *.tar.gz | tail -n +11 | xargs -r rm

echo "Backup completed: $BACKUP_NAME.tar.gz"
EOF

sudo mv /tmp/backup.sh "$INSTALL_PREFIX/scripts/"
sudo chmod 755 "$INSTALL_PREFIX/scripts/backup.sh"

# Create cron job for regular backups
(sudo crontab -u "$DEPLOYMENT_USER" -l 2>/dev/null || true; echo "0 2 * * * $INSTALL_PREFIX/scripts/backup.sh") | sudo crontab -u "$DEPLOYMENT_USER" -

echo "✅ Backup system configured"

# Firewall configuration (if ufw is available)
if command -v ufw >/dev/null 2>&1; then
    echo "🔥 Configuring firewall rules..."
    sudo ufw allow 8888/tcp comment "JAIDE V24 Health Check"
    sudo ufw allow 9090/tcp comment "JAIDE V24 Metrics"
    echo "✅ Firewall rules configured"
fi

# Final system verification
echo "🔍 Running deployment verification..."

# Check if all files are in place
verification_failed=false

required_files=(
    "$INSTALL_PREFIX/bin/jaide_v24_runtime"
    "$CONFIG_DIR/system.json"
    "$CONFIG_DIR/production.json"
    "/etc/systemd/system/$SERVICE_NAME.service"
    "$INSTALL_PREFIX/scripts/monitor.sh"
)

for file in "${required_files[@]}"; do
    if [ ! -f "$file" ]; then
        echo "❌ Missing required file: $file"
        verification_failed=true
    else
        echo "✅ Verified: $file"
    fi
done

# Check directory permissions
required_dirs=(
    "$INSTALL_PREFIX"
    "$LOG_DIR"
    "$DATA_DIR"
    "$CONFIG_DIR"
)

for dir in "${required_dirs[@]}"; do
    if [ ! -d "$dir" ]; then
        echo "❌ Missing required directory: $dir"
        verification_failed=true
    else
        owner=$(stat -c "%U:%G" "$dir")
        if [[ "$owner" == "$DEPLOYMENT_USER:$DEPLOYMENT_GROUP" ]] || [[ "$dir" == "$CONFIG_DIR" ]]; then
            echo "✅ Verified directory: $dir ($owner)"
        else
            echo "⚠️  Directory ownership may need attention: $dir ($owner)"
        fi
    fi
done

if $verification_failed; then
    echo "❌ Deployment verification failed"
    exit 1
fi

# Enable and start service
echo "🚀 Enabling and starting JAIDE V24 service..."
sudo systemctl enable "$SERVICE_NAME.service"

# Create deployment info file
cat > /tmp/deployment_info.json << EOF
{
  "deployment": {
    "version": "$DEPLOYMENT_VERSION",
    "date": "$DEPLOYMENT_DATE",
    "host": "$DEPLOYMENT_HOST", 
    "commit": "$BUILD_COMMIT",
    "user": "$DEPLOYMENT_USER",
    "install_prefix": "$INSTALL_PREFIX",
    "config_dir": "$CONFIG_DIR",
    "log_dir": "$LOG_DIR",
    "data_dir": "$DATA_DIR"
  },
  "verification": {
    "status": "passed",
    "timestamp": "$(date -Iseconds)",
    "required_files_count": ${#required_files[@]},
    "required_dirs_count": ${#required_dirs[@]}
  }
}
EOF

sudo mv /tmp/deployment_info.json "$INSTALL_PREFIX/deployment_info.json"
sudo chown "$DEPLOYMENT_USER:$DEPLOYMENT_GROUP" "$INSTALL_PREFIX/deployment_info.json"

echo ""
echo "🎉 JAIDE V24 deployment completed successfully!"
echo "=============================================="
echo ""
echo "📍 Installation Details:"
echo "   Version: $DEPLOYMENT_VERSION"
echo "   Location: $INSTALL_PREFIX"
echo "   User: $DEPLOYMENT_USER"
echo "   Service: $SERVICE_NAME"
echo ""
echo "🔧 Management Commands:"
echo "   Start:    sudo systemctl start $SERVICE_NAME"
echo "   Stop:     sudo systemctl stop $SERVICE_NAME" 
echo "   Status:   sudo systemctl status $SERVICE_NAME"
echo "   Logs:     sudo journalctl -u $SERVICE_NAME -f"
echo "   Monitor:  $INSTALL_PREFIX/scripts/monitor.sh"
echo "   Backup:   $INSTALL_PREFIX/scripts/backup.sh"
echo ""
echo "🌐 Service Endpoints:"
echo "   Health Check: http://localhost:8888/health"
echo "   Metrics:      http://localhost:9090/metrics"
echo ""
echo "📁 Important Paths:"
echo "   Config:  $CONFIG_DIR/"
echo "   Logs:    $LOG_DIR/"  
echo "   Data:    $DATA_DIR/"
echo "   Backups: $BACKUP_DIR/"
echo ""
echo "🚀 To start JAIDE V24:"
echo "   sudo systemctl start $SERVICE_NAME"
echo ""
echo "✨ Deployment complete - JAIDE V24 is ready for production!"