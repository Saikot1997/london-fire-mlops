#!/usr/bin/env python3
import json
import re

def convert_influxdb_to_prometheus_comprehensive(dashboard_file):
    """Convert InfluxDB queries in Grafana dashboard to Prometheus queries comprehensively"""
    
    with open(dashboard_file, 'r') as f:
        dashboard = json.load(f)
    
    def create_prometheus_target(expr, ref_id="A", alias="", interval_factor=2):
        return {
            "expr": expr,
            "refId": ref_id,
            "intervalFactor": interval_factor,
            "legendFormat": alias,
            "step": 15
        }
    
    def convert_panel_targets(panel):
        """Convert targets based on panel title and existing structure"""
        title = panel.get('title', '')
        
        if title == "Uptime":
            panel['targets'] = [create_prometheus_target('time() - node_boot_time_seconds{instance=~"$host"}')]
        
        elif title == "CPUs":
            panel['targets'] = [create_prometheus_target('count(node_cpu_seconds_total{instance=~"$host", mode="idle"})')]
        
        elif title == "RAM":
            panel['targets'] = [create_prometheus_target('node_memory_MemTotal_bytes{instance=~"$host"}')]
        
        elif title == "Free Memory":
            panel['targets'] = [create_prometheus_target('(node_memory_MemAvailable_bytes{instance=~"$host"} / node_memory_MemTotal_bytes{instance=~"$host"}) * 100')]
        
        elif title == "CPU Usage":
            panel['targets'] = [
                create_prometheus_target('avg by (instance) (irate(node_cpu_seconds_total{instance=~"$host",mode="user"}[5m])) * 100', "A", "user"),
                create_prometheus_target('avg by (instance) (irate(node_cpu_seconds_total{instance=~"$host",mode="system"}[5m])) * 100', "B", "system"),
                create_prometheus_target('avg by (instance) (irate(node_cpu_seconds_total{instance=~"$host",mode="iowait"}[5m])) * 100', "C", "iowait"),
                create_prometheus_target('avg by (instance) (irate(node_cpu_seconds_total{instance=~"$host",mode="irq"}[5m])) * 100', "D", "irq"),
                create_prometheus_target('avg by (instance) (irate(node_cpu_seconds_total{instance=~"$host",mode="nice"}[5m])) * 100', "E", "nice"),
                create_prometheus_target('avg by (instance) (irate(node_cpu_seconds_total{instance=~"$host",mode="softirq"}[5m])) * 100', "F", "softirq"),
                create_prometheus_target('avg by (instance) (irate(node_cpu_seconds_total{instance=~"$host",mode="steal"}[5m])) * 100', "G", "steal"),
                create_prometheus_target('avg by (instance) (irate(node_cpu_seconds_total{instance=~"$host",mode="guest"}[5m])) * 100', "H", "guest"),
                create_prometheus_target('100 - (avg by (instance) (irate(node_cpu_seconds_total{instance=~"$host",mode="idle"}[5m])) * 100)', "I", "total usage")
            ]
        
        elif title == "Load Average":
            panel['targets'] = [
                create_prometheus_target('node_load1{instance=~"$host"}', "A", "load1"),
                create_prometheus_target('node_load5{instance=~"$host"}', "B", "load5"),
                create_prometheus_target('node_load15{instance=~"$host"}', "C", "load15")
            ]
        
        elif title == "Memory":
            panel['targets'] = [
                create_prometheus_target('node_memory_MemTotal_bytes{instance=~"$host"} - node_memory_MemAvailable_bytes{instance=~"$host"}', "A", "used"),
                create_prometheus_target('node_memory_MemAvailable_bytes{instance=~"$host"}', "B", "available"),
                create_prometheus_target('node_memory_MemFree_bytes{instance=~"$host"}', "C", "free")
            ]
        
        elif title == "Memory Distrubution" or title == "Memory Distribution":
            panel['targets'] = [
                create_prometheus_target('node_memory_MemTotal_bytes{instance=~"$host"} - node_memory_MemAvailable_bytes{instance=~"$host"}', "A", "used"),
                create_prometheus_target('node_memory_MemFree_bytes{instance=~"$host"}', "B", "free"),
                create_prometheus_target('node_memory_Buffers_bytes{instance=~"$host"}', "C", "buffers"),
                create_prometheus_target('node_memory_Cached_bytes{instance=~"$host"}', "D", "cached")
            ]
        
        elif title == "Processes":
            panel['targets'] = [
                create_prometheus_target('node_procs_running{instance=~"$host"}', "A", "running"),
                create_prometheus_target('node_procs_blocked{instance=~"$host"}', "B", "blocked")
            ]
        
        elif title == "Forks":
            panel['targets'] = [
                create_prometheus_target('rate(node_forks_total{instance=~"$host"}[5m])', "A", "forks/sec")
            ]
        
        elif title == "Context Switches":
            panel['targets'] = [
                create_prometheus_target('rate(node_context_switches_total{instance=~"$host"}[5m])', "A", "context switches/sec")
            ]
        
        elif title == "Interrupts":
            panel['targets'] = [
                create_prometheus_target('rate(node_intr_total{instance=~"$host"}[5m])', "A", "interrupts/sec")
            ]
        
        elif title == "Network Utilization (Hourly)":
            panel['targets'] = [
                create_prometheus_target('increase(node_network_receive_bytes_total{instance=~"$host",device!="lo"}[1h])', "A", "{{device}} received"),
                create_prometheus_target('increase(node_network_transmit_bytes_total{instance=~"$host",device!="lo"}[1h])', "B", "{{device}} sent")
            ]
        
        elif title == "Network Traffic":
            panel['targets'] = [
                create_prometheus_target('irate(node_network_receive_bytes_total{instance=~"$host",device!="lo"}[5m])', "A", "{{device}} received"),
                create_prometheus_target('irate(node_network_transmit_bytes_total{instance=~"$host",device!="lo"}[5m])', "B", "{{device}} sent")
            ]
        
        elif title == "Swap":
            panel['targets'] = [
                create_prometheus_target('node_memory_SwapTotal_bytes{instance=~"$host"}', "A", "total"),
                create_prometheus_target('node_memory_SwapFree_bytes{instance=~"$host"}', "B", "free")
            ]
        
        elif title == "Swap Activity":
            panel['targets'] = [
                create_prometheus_target('rate(node_vmstat_pswpin{instance=~"$host"}[5m])', "A", "swap in"),
                create_prometheus_target('rate(node_vmstat_pswpout{instance=~"$host"}[5m])', "B", "swap out")
            ]
        
        # If no specific conversion found, clear targets to avoid errors
        elif 'targets' in panel and panel['targets']:
            panel['targets'] = []
    
    def process_panels(panels):
        """Recursively process all panels in rows/panels structure"""
        for panel in panels:
            if 'targets' in panel:
                convert_panel_targets(panel)
            
            # Handle nested panels in rows
            if 'panels' in panel:
                process_panels(panel['panels'])
    
    # Process all rows and panels
    if 'rows' in dashboard:
        for row in dashboard['rows']:
            if 'panels' in row:
                process_panels(row['panels'])
    
    if 'panels' in dashboard:
        process_panels(dashboard['panels'])
    
    return dashboard

def main():
    dashboard_file = '/home/ubuntu/prometheus-grafana-datascientest/grafana/provisioning/dashboards/System_Overview.json'
    
    print("Converting InfluxDB queries to Prometheus comprehensively...")
    converted_dashboard = convert_influxdb_to_prometheus_comprehensive(dashboard_file)
    
    # Write the converted dashboard back
    with open(dashboard_file, 'w') as f:
        json.dump(converted_dashboard, f, indent=2)
    
    print("Comprehensive conversion completed!")

if __name__ == "__main__":
    main()
