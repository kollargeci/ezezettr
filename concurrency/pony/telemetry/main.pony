use "collections"
use "time"
use "net"
use "serialise"
use "promises"
use "random"

// Performance metrics collection
class MetricsData
  var cpu_usage: F64 = 0.0
  var memory_usage: U64 = 0
  var gpu_utilization: F64 = 0.0
  var network_throughput: F64 = 0.0
  var disk_io_rate: F64 = 0.0
  var active_connections: U64 = 0
  var error_rate: F64 = 0.0
  var latency_p50: F64 = 0.0
  var latency_p95: F64 = 0.0
  var latency_p99: F64 = 0.0
  var timestamp: U64 = 0
  
  new create() =>
    timestamp = Time.nanos()
  
  fun ref update_cpu(usage: F64) =>
    cpu_usage = usage
  
  fun ref update_memory(usage: U64) =>
    memory_usage = usage
  
  fun ref update_gpu(utilization: F64) =>
    gpu_utilization = utilization
  
  fun ref update_network(throughput: F64) =>
    network_throughput = throughput
  
  fun ref update_latencies(p50: F64, p95: F64, p99: F64) =>
    latency_p50 = p50
    latency_p95 = p95
    latency_p99 = p99
  
  fun box to_json(): String =>
    "{" +
    "\"timestamp\":" + timestamp.string() + "," +
    "\"cpu_usage\":" + cpu_usage.string() + "," +
    "\"memory_usage\":" + memory_usage.string() + "," +
    "\"gpu_utilization\":" + gpu_utilization.string() + "," +
    "\"network_throughput\":" + network_throughput.string() + "," +
    "\"disk_io_rate\":" + disk_io_rate.string() + "," +
    "\"active_connections\":" + active_connections.string() + "," +
    "\"error_rate\":" + error_rate.string() + "," +
    "\"latency_p50\":" + latency_p50.string() + "," +
    "\"latency_p95\":" + latency_p95.string() + "," +
    "\"latency_p99\":" + latency_p99.string() +
    "}"

// System resource monitor
actor SystemMonitor
  let _metrics: MetricsData = MetricsData
  let _timers: Timers = Timers
  let _collectors: Array[MetricsCollector tag] = Array[MetricsCollector tag]
  var _collection_interval: U64 = 1_000_000_000 // 1 second in nanoseconds
  var _monitoring_active: Bool = false
  
  new create(interval: U64 = 1_000_000_000) =>
    _collection_interval = interval
    _monitoring_active = true
    start_monitoring()
  
  be start_monitoring() =>
    if _monitoring_active then
      let timer = Timer(CollectSystemMetrics(this), 0, _collection_interval)
      _timers(consume timer)
    end
  
  be collect_metrics() =>
    // Simulate advanced system metrics collection
    let cpu = simulate_cpu_usage()
    let memory = simulate_memory_usage()
    let gpu = simulate_gpu_utilization()
    let network = simulate_network_throughput()
    
    _metrics.update_cpu(cpu)
    _metrics.update_memory(memory)
    _metrics.update_gpu(gpu)
    _metrics.update_network(network)
    
    // Collect latency percentiles
    let p50 = simulate_latency(50)
    let p95 = simulate_latency(95)  
    let p99 = simulate_latency(99)
    _metrics.update_latencies(p50, p95, p99)
    
    // Notify all collectors
    for collector in _collectors.values() do
      collector.receive_metrics(_metrics)
    end
  
  be register_collector(collector: MetricsCollector tag) =>
    _collectors.push(collector)
  
  be get_current_metrics(callback: {(MetricsData)} val) =>
    callback(_metrics)
  
  be stop_monitoring() =>
    _monitoring_active = false
    _timers.dispose()
  
  fun simulate_cpu_usage(): F64 =>
    let base = 25.0
    let variation = Random.real() * 50.0
    base + variation
  
  fun simulate_memory_usage(): U64 =>
    let base: U64 = 2048 * 1024 * 1024 // 2GB base
    let variation = (Random.real() * 0.5) * base.f64()
    base + variation.u64()
  
  fun simulate_gpu_utilization(): F64 =>
    let base = 60.0
    let variation = Random.real() * 30.0
    base + variation
  
  fun simulate_network_throughput(): F64 =>
    let base = 100.0 // MB/s
    let variation = Random.real() * 100.0
    base + variation
  
  fun simulate_latency(percentile: U8): F64 =>
    match percentile
    | 50 => 5.0 + (Random.real() * 10.0)
    | 95 => 20.0 + (Random.real() * 30.0)
    | 99 => 100.0 + (Random.real() * 200.0)
    else
      1.0 + (Random.real() * 5.0)
    end

class CollectSystemMetrics is TimerNotify
  let _monitor: SystemMonitor
  
  new create(monitor: SystemMonitor) =>
    _monitor = monitor
  
  fun ref apply(timer: Timer, count: U64): Bool =>
    _monitor.collect_metrics()
    true

// Individual metrics collector for specific subsystems
actor MetricsCollector
  let _subsystem: String
  let _metrics_history: Array[MetricsData] = Array[MetricsData]
  let _max_history_size: USize = 1000
  var _alert_thresholds: Map[String, F64] = Map[String, F64]
  let _aggregator: (TelemetryAggregator tag | None) = None
  
  new create(subsystem: String) =>
    _subsystem = subsystem
    setup_default_thresholds()
  
  be setup_default_thresholds() =>
    _alert_thresholds("cpu_usage") = 90.0
    _alert_thresholds("memory_usage") = 85.0
    _alert_thresholds("gpu_utilization") = 95.0
    _alert_thresholds("error_rate") = 5.0
    _alert_thresholds("latency_p99") = 1000.0
  
  be receive_metrics(metrics: MetricsData) =>
    // Store metrics with size limit
    if _metrics_history.size() >= _max_history_size then
      try _metrics_history.shift()? end
    end
    _metrics_history.push(metrics)
    
    // Check for alerts
    check_alert_conditions(metrics)
    
    // Forward to aggregator if available
    match _aggregator
    | let agg: TelemetryAggregator tag => agg.aggregate_subsystem_metrics(_subsystem, metrics)
    end
  
  be check_alert_conditions(metrics: MetricsData) =>
    if metrics.cpu_usage > _alert_thresholds("cpu_usage")? then
      trigger_alert("CPU usage exceeded threshold: " + metrics.cpu_usage.string() + "%")
    end
    
    if (metrics.memory_usage.f64() / (1024.0 * 1024.0 * 1024.0)) > (_alert_thresholds("memory_usage")? / 100.0 * 64.0) then
      trigger_alert("Memory usage exceeded threshold")
    end
    
    if metrics.gpu_utilization > _alert_thresholds("gpu_utilization")? then
      trigger_alert("GPU utilization exceeded threshold: " + metrics.gpu_utilization.string() + "%")
    end
    
    if metrics.latency_p99 > _alert_thresholds("latency_p99")? then
      trigger_alert("P99 latency exceeded threshold: " + metrics.latency_p99.string() + "ms")
    end
  
  be trigger_alert(message: String) =>
    @printf[I32]("[ALERT] %s: %s\n".cstring(), _subsystem.cstring(), message.cstring())
  
  be set_aggregator(agg: TelemetryAggregator tag) =>
    _aggregator = agg
  
  be get_metrics_summary(callback: {(String, USize, F64)} val) =>
    let count = _metrics_history.size()
    var avg_cpu: F64 = 0.0
    
    if count > 0 then
      var total_cpu: F64 = 0.0
      for metric in _metrics_history.values() do
        total_cpu = total_cpu + metric.cpu_usage
      end
      avg_cpu = total_cpu / count.f64()
    end
    
    callback(_subsystem, count, avg_cpu)

// Central telemetry aggregator
actor TelemetryAggregator
  let _subsystem_metrics: Map[String, Array[MetricsData]] = Map[String, Array[MetricsData]]
  let _global_stats: Map[String, F64] = Map[String, F64]
  let _collectors: Array[MetricsCollector tag] = Array[MetricsCollector tag]
  let _timers: Timers = Timers
  var _aggregation_interval: U64 = 5_000_000_000 // 5 seconds
  
  new create(num_collectors: USize = 8, interval: U64 = 5_000_000_000) =>
    _aggregation_interval = interval
    
    // Create collectors for different subsystems
    let subsystems = ["gpu", "cpu", "memory", "network", "storage", "chapel", "rosette", "kernel"]
    
    for (i, subsystem) in subsystems.pairs() do
      if i < num_collectors then
        let collector = MetricsCollector(subsystem)
        collector.set_aggregator(this)
        _collectors.push(collector)
        _subsystem_metrics(subsystem) = Array[MetricsData]
      end
    end
    
    start_aggregation_timer()
  
  be start_aggregation_timer() =>
    let timer = Timer(AggregateMetrics(this), _aggregation_interval, _aggregation_interval)
    _timers(consume timer)
  
  be aggregate_subsystem_metrics(subsystem: String, metrics: MetricsData) =>
    try
      let subsystem_data = _subsystem_metrics(subsystem)?
      
      // Limit history per subsystem
      if subsystem_data.size() >= 100 then
        try subsystem_data.shift()? end
      end
      
      subsystem_data.push(metrics)
    else
      // Create new subsystem entry
      let new_array = Array[MetricsData]
      new_array.push(metrics)
      _subsystem_metrics(subsystem) = new_array
    end
  
  be perform_aggregation() =>
    // Calculate global statistics across all subsystems
    var total_cpu: F64 = 0.0
    var total_memory: U64 = 0
    var total_gpu: F64 = 0.0
    var max_latency_p99: F64 = 0.0
    var subsystem_count: USize = 0
    
    for (subsystem, metrics_array) in _subsystem_metrics.pairs() do
      if metrics_array.size() > 0 then
        try
          let latest = metrics_array(metrics_array.size() - 1)?
          total_cpu = total_cpu + latest.cpu_usage
          total_memory = total_memory + latest.memory_usage
          total_gpu = total_gpu + latest.gpu_utilization
          max_latency_p99 = max_latency_p99.max(latest.latency_p99)
          subsystem_count = subsystem_count + 1
        end
      end
    end
    
    if subsystem_count > 0 then
      _global_stats("avg_cpu_usage") = total_cpu / subsystem_count.f64()
      _global_stats("total_memory_usage") = total_memory.f64()
      _global_stats("avg_gpu_utilization") = total_gpu / subsystem_count.f64()
      _global_stats("max_latency_p99") = max_latency_p99
      _global_stats("active_subsystems") = subsystem_count.f64()
    end
  
  be get_global_stats(callback: {(Map[String, F64] val)} val) =>
    callback(_global_stats.clone())
  
  be get_subsystem_count() =>
    @printf[I32]("Active subsystems: %zu\n".cstring(), _subsystem_metrics.size())
  
  be shutdown() =>
    _timers.dispose()

class AggregateMetrics is TimerNotify
  let _aggregator: TelemetryAggregator
  
  new create(aggregator: TelemetryAggregator) =>
    _aggregator = aggregator
  
  fun ref apply(timer: Timer, count: U64): Bool =>
    _aggregator.perform_aggregation()
    true

// Health monitoring for distributed services
actor HealthMonitor
  let _services: Map[String, Bool] = Map[String, Bool]
  let _last_heartbeat: Map[String, U64] = Map[String, U64]
  let _service_endpoints: Map[String, String] = Map[String, String]
  let _health_check_interval: U64 = 10_000_000_000 // 10 seconds
  let _timers: Timers = Timers
  var _monitoring_active: Bool = false
  
  new create() =>
    setup_services()
    _monitoring_active = true
    start_health_monitoring()
  
  be setup_services() =>
    // Register V24 services
    _services("meta_runtime") = true
    _services("gpu_adapter") = true
    _services("chapel_runner") = true  
    _services("rosette_service") = true
    _services("futhark_kernels") = true
    _services("sycl_backend") = true
    _services("pony_telemetry") = true
    _services("python_bridge") = true
    
    // Service endpoints for health checks
    _service_endpoints("rosette_service") = "http://localhost:8080/health"
    _service_endpoints("python_bridge") = "http://localhost:8000/health"
  
  be start_health_monitoring() =>
    if _monitoring_active then
      let timer = Timer(PerformHealthCheck(this), _health_check_interval, _health_check_interval)
      _timers(consume timer)
    end
  
  be heartbeat(service: String) =>
    _services(service) = true
    _last_heartbeat(service) = Time.nanos()
    @printf[I32]("Heartbeat received from %s\n".cstring(), service.cstring())
  
  be check_service_health() =>
    let current_time = Time.nanos()
    let timeout_threshold: U64 = 30_000_000_000 // 30 seconds
    
    for (service, last_time) in _last_heartbeat.pairs() do
      if (current_time - last_time) > timeout_threshold then
        _services(service) = false
        @printf[I32]("[CRITICAL] Service %s is unresponsive (last seen: %llu ns ago)\n".cstring(), 
                     service.cstring(), (current_time - last_time))
        trigger_service_recovery(service)
      end
    end
  
  be trigger_service_recovery(service: String) =>
    @printf[I32]("[RECOVERY] Attempting to recover service: %s\n".cstring(), service.cstring())
    // In a real implementation, this would trigger service restart logic
  
  be get_service_status(callback: {(Map[String, Bool] val)} val) =>
    callback(_services.clone())
  
  be register_service(service: String, endpoint: String = "") =>
    _services(service) = true
    _last_heartbeat(service) = Time.nanos()
    if endpoint.size() > 0 then
      _service_endpoints(service) = endpoint
    end
    @printf[I32]("Registered service: %s\n".cstring(), service.cstring())
  
  be stop_monitoring() =>
    _monitoring_active = false
    _timers.dispose()

class PerformHealthCheck is TimerNotify
  let _monitor: HealthMonitor
  
  new create(monitor: HealthMonitor) =>
    _monitor = monitor
  
  fun ref apply(timer: Timer, count: U64): Bool =>
    _monitor.check_service_health()
    true

// Performance alerting system
actor AlertManager
  let _alert_rules: Map[String, F64] = Map[String, F64]
  let _active_alerts: Map[String, U64] = Map[String, U64]
  let _alert_history: Array[String] = Array[String]
  var _max_history: USize = 1000
  
  new create() =>
    setup_alert_rules()
  
  be setup_alert_rules() =>
    // Critical performance thresholds
    _alert_rules("cpu_usage") = 95.0
    _alert_rules("memory_usage") = 90.0
    _alert_rules("gpu_utilization") = 98.0
    _alert_rules("latency_p99") = 2000.0
    _alert_rules("error_rate") = 10.0
    _alert_rules("disk_usage") = 85.0
  
  be check_metrics(metrics: MetricsData) =>
    check_cpu_alert(metrics.cpu_usage)
    check_gpu_alert(metrics.gpu_utilization)  
    check_latency_alert(metrics.latency_p99)
    check_error_rate_alert(metrics.error_rate)
  
  be check_cpu_alert(cpu_usage: F64) =>
    let threshold = _alert_rules("cpu_usage")?
    if cpu_usage > threshold then
      fire_alert("CPU_HIGH", "CPU usage " + cpu_usage.string() + "% exceeds threshold " + threshold.string() + "%")
    else
      resolve_alert("CPU_HIGH")
    end
  
  be check_gpu_alert(gpu_util: F64) =>
    let threshold = _alert_rules("gpu_utilization")?
    if gpu_util > threshold then
      fire_alert("GPU_HIGH", "GPU utilization " + gpu_util.string() + "% exceeds threshold " + threshold.string() + "%")
    else
      resolve_alert("GPU_HIGH")
    end
  
  be check_latency_alert(latency: F64) =>
    let threshold = _alert_rules("latency_p99")?
    if latency > threshold then
      fire_alert("LATENCY_HIGH", "P99 latency " + latency.string() + "ms exceeds threshold " + threshold.string() + "ms")
    else
      resolve_alert("LATENCY_HIGH")
    end
  
  be check_error_rate_alert(error_rate: F64) =>
    let threshold = _alert_rules("error_rate")?
    if error_rate > threshold then
      fire_alert("ERROR_RATE_HIGH", "Error rate " + error_rate.string() + "% exceeds threshold " + threshold.string() + "%")
    else
      resolve_alert("ERROR_RATE_HIGH")
    end
  
  be fire_alert(alert_id: String, message: String) =>
    let current_time = Time.nanos()
    
    // Check if alert is already active
    try
      let last_fired = _active_alerts(alert_id)?
      if (current_time - last_fired) < 300_000_000_000 then // 5 minutes cooldown
        return
      end
    end
    
    _active_alerts(alert_id) = current_time
    
    let alert_message = "[ALERT] " + alert_id + ": " + message
    @printf[I32]("%s\n".cstring(), alert_message.cstring())
    
    // Add to history
    if _alert_history.size() >= _max_history then
      try _alert_history.shift()? end
    end
    _alert_history.push(alert_message)
  
  be resolve_alert(alert_id: String) =>
    try
      _active_alerts.remove(alert_id)?
      @printf[I32]("[RESOLVED] Alert %s has been resolved\n".cstring(), alert_id.cstring())
    end
  
  be get_active_alerts(callback: {(USize)} val) =>
    callback(_active_alerts.size())

// Main telemetry coordinator
actor Main
  let _system_monitor: SystemMonitor
  let _aggregator: TelemetryAggregator
  let _health_monitor: HealthMonitor
  let _alert_manager: AlertManager
  
  new create(env: Env) =>
    env.out.print("🚀 Starting JAIDE V24 Pony Telemetry System")
    env.out.print("==========================================")
    
    // Initialize all telemetry components
    _system_monitor = SystemMonitor(1_000_000_000) // 1 second intervals
    _aggregator = TelemetryAggregator(8, 5_000_000_000) // 8 collectors, 5 second aggregation
    _health_monitor = HealthMonitor
    _alert_manager = AlertManager
    
    // Register system monitor with aggregator
    _system_monitor.register_collector(_aggregator)
    
    // Register core V24 services with health monitor
    _health_monitor.register_service("meta_runtime")
    _health_monitor.register_service("gpu_adapter")
    _health_monitor.register_service("chapel_runner")
    _health_monitor.register_service("rosette_service", "http://localhost:8080/health")
    _health_monitor.register_service("python_bridge", "http://localhost:8000/health")
    
    env.out.print("✅ System Monitor initialized with 1s collection interval")
    env.out.print("✅ Telemetry Aggregator initialized with 8 collectors")
    env.out.print("✅ Health Monitor initialized for 5 services")
    env.out.print("✅ Alert Manager initialized with performance thresholds")
    
    // Start periodic status reporting
    start_status_reporting(env)
    
    env.out.print("🎉 JAIDE V24 Pony Telemetry System is operational!")
  
  be start_status_reporting(env: Env) =>
    let timers = Timers
    let status_timer = Timer(StatusReport(env, _aggregator, _health_monitor, _alert_manager), 
                           30_000_000_000, 30_000_000_000) // Every 30 seconds
    timers(consume status_timer)

class StatusReport is TimerNotify
  let _env: Env
  let _aggregator: TelemetryAggregator
  let _health_monitor: HealthMonitor
  let _alert_manager: AlertManager
  
  new create(env: Env, aggregator: TelemetryAggregator, 
             health_monitor: HealthMonitor, alert_manager: AlertManager) =>
    _env = env
    _aggregator = aggregator
    _health_monitor = health_monitor
    _alert_manager = alert_manager
  
  fun ref apply(timer: Timer, count: U64): Bool =>
    _env.out.print("\n=== JAIDE V24 TELEMETRY STATUS REPORT ===")
    
    _aggregator.get_global_stats({(stats: Map[String, F64] val) =>
      _env.out.print("Global Statistics:")
      for (key, value) in stats.pairs() do
        _env.out.print("  " + key + ": " + value.string())
      end
    })
    
    _health_monitor.get_service_status({(services: Map[String, Bool] val) =>
      var healthy_count: USize = 0
      var total_count: USize = 0
      
      for (service, status) in services.pairs() do
        total_count = total_count + 1
        if status then healthy_count = healthy_count + 1 end
      end
      
      _env.out.print("Service Health: " + healthy_count.string() + "/" + total_count.string() + " services healthy")
    })
    
    _alert_manager.get_active_alerts({(alert_count: USize) =>
      if alert_count > 0 then
        _env.out.print("⚠️  Active Alerts: " + alert_count.string())
      else
        _env.out.print("✅ No active alerts")
      end
    })
    
    _env.out.print("=========================================")
    true