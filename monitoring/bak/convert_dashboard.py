#!/usr/bin/env python3
import json
import re

def convert_influxdb_to_prometheus(dashboard_file):
    """Convert InfluxDB queries in Grafana dashboard to Prometheus queries"""
    
    with open(dashboard_file, 'r') as f:
        dashboard = json.load(f)
    
    # Mapping of InfluxDB measurements and fields to Prometheus metrics
    prometheus_mappings = {
        # System metrics
        ('system', 'uptime'): 'time() - node_boot_time_seconds{instance=~"$instance"}',
        ('system', 'n_cpus'): 'count(count by (cpu) (node_cpu_seconds_total{instance=~"$instance",mode="idle"}))',
        ('system', 'load1'): 'node_load1{instance=~"$instance"}',
        ('system', 'load5'): 'node_load5{instance=~"$instance"}',
        ('system', 'load15'): 'node_load15{instance=~"$instance"}',
        
        # Memory metrics
        ('mem', 'total'): 'node_memory_MemTotal_bytes{instance=~"$instance"}',
        ('mem', 'available'): 'node_memory_MemAvailable_bytes{instance=~"$instance"}',
        ('mem', 'used'): 'node_memory_MemTotal_bytes{instance=~"$instance"} - node_memory_MemAvailable_bytes{instance=~"$instance"}',
        ('mem', 'free'): 'node_memory_MemFree_bytes{instance=~"$instance"}',
        ('mem', 'cached'): 'node_memory_Cached_bytes{instance=~"$instance"}',
        ('mem', 'buffered'): 'node_memory_Buffers_bytes{instance=~"$instance"}',
        ('mem', 'used_percent'): '(1 - (node_memory_MemAvailable_bytes{instance=~"$instance"} / node_memory_MemTotal_bytes{instance=~"$instance"})) * 100',
        
        # CPU metrics - all should use instance filter
        ('cpu', 'usage_idle'): '100 - (avg by (instance) (irate(node_cpu_seconds_total{instance=~"$instance",mode="idle"}[5m])) * 100)',
        ('cpu', 'usage_system'): 'avg by (instance) (irate(node_cpu_seconds_total{instance=~"$instance",mode="system"}[5m])) * 100',
        ('cpu', 'usage_user'): 'avg by (instance) (irate(node_cpu_seconds_total{instance=~"$instance",mode="user"}[5m])) * 100',
        ('cpu', 'usage_iowait'): 'avg by (instance) (irate(node_cpu_seconds_total{instance=~"$instance",mode="iowait"}[5m])) * 100',
        ('cpu', 'usage_irq'): 'avg by (instance) (irate(node_cpu_seconds_total{instance=~"$instance",mode="irq"}[5m])) * 100',
        ('cpu', 'usage_nice'): 'avg by (instance) (irate(node_cpu_seconds_total{instance=~"$instance",mode="nice"}[5m])) * 100',
        ('cpu', 'usage_softirq'): 'avg by (instance) (irate(node_cpu_seconds_total{instance=~"$instance",mode="softirq"}[5m])) * 100',
        ('cpu', 'usage_steal'): 'avg by (instance) (irate(node_cpu_seconds_total{instance=~"$instance",mode="steal"}[5m])) * 100',
        ('cpu', 'usage_guest'): 'avg by (instance) (irate(node_cpu_seconds_total{instance=~"$instance",mode="guest"}[5m])) * 100',
        
        # Disk metrics
        ('disk', 'total'): 'sum(node_filesystem_size_bytes{instance=~"$instance",fstype!="tmpfs"})',
        ('disk', 'used'): 'sum(node_filesystem_size_bytes{instance=~"$instance",fstype!="tmpfs"} - node_filesystem_free_bytes{instance=~"$instance",fstype!="tmpfs"})',
        ('disk', 'free'): 'sum(node_filesystem_free_bytes{instance=~"$instance",fstype!="tmpfs"})',
        ('disk', 'used_percent'): '(1 - sum(node_filesystem_free_bytes{instance=~"$instance",fstype!="tmpfs"}) / sum(node_filesystem_size_bytes{instance=~"$instance",fstype!="tmpfs"})) * 100',
        
        # Network metrics
        ('net', 'bytes_recv'): 'sum(irate(node_network_receive_bytes_total{instance=~"$instance"}[5m]))',
        ('net', 'bytes_sent'): 'sum(irate(node_network_transmit_bytes_total{instance=~"$instance"}[5m]))',
        ('net', 'packets_recv'): 'sum(irate(node_network_receive_packets_total{instance=~"$instance"}[5m]))',
        ('net', 'packets_sent'): 'sum(irate(node_network_transmit_packets_total{instance=~"$instance"}[5m]))',
        
        # Additional metrics that might be used
        ('processes', 'running'): 'node_procs_running{instance=~"$instance"}',
        ('processes', 'blocked'): 'node_procs_blocked{instance=~"$instance"}',
        ('processes', 'total'): 'node_processes{instance=~"$instance"}',
        
        # Kernel metrics
        ('kernel', 'processes_forked'): 'irate(node_forks_total{instance=~"$instance"}[5m])',
        ('kernel', 'context_switches'): 'irate(node_context_switches_total{instance=~"$instance"}[5m])',
        ('kernel', 'interrupts'): 'irate(node_intr_total{instance=~"$instance"}[5m])',
        
        # Swap metrics
        ('swap', 'total'): 'node_memory_SwapTotal_bytes{instance=~"$instance"}',
        ('swap', 'free'): 'node_memory_SwapFree_bytes{instance=~"$instance"}',
        ('swap', 'used'): 'node_memory_SwapTotal_bytes{instance=~"$instance"} - node_memory_SwapFree_bytes{instance=~"$instance"}',
        ('swap', 'in'): 'irate(node_vmstat_pswpin{instance=~"$instance"}[5m])',
        ('swap', 'out'): 'irate(node_vmstat_pswpout{instance=~"$instance"}[5m])',
        
        # Memory percentage
        ('mem', 'available_percent'): '(node_memory_MemAvailable_bytes{instance=~"$instance"} / node_memory_MemTotal_bytes{instance=~"$instance"}) * 100',
    }
    
    def convert_target(target):
        """Convert a single InfluxDB target to Prometheus"""
        if target.get('dsType') == 'influxdb':
            measurement = target.get('measurement', '')
            
            # Extract field name from select array
            field_name = ''
            if 'select' in target and target['select']:
                for select_item in target['select']:
                    if isinstance(select_item, list):
                        for param in select_item:
                            if param.get('type') == 'field' and 'params' in param:
                                field_name = param['params'][0] if param['params'] else ''
                                break
            
            # Look up the Prometheus equivalent
            prometheus_query = prometheus_mappings.get((measurement, field_name))
            
            if not prometheus_query:
                # Try to create a reasonable default for unmapped metrics
                if measurement == 'cpu' and 'usage' in field_name:
                    mode = field_name.replace('usage_', '')
                    prometheus_query = f'avg by (instance) (irate(node_cpu_seconds_total{{instance=~"$instance",mode="{mode}"}}[5m])) * 100'
                elif measurement == 'mem':
                    prometheus_query = f'node_memory_{field_name.title()}{{instance=~"$instance"}}'
                elif measurement == 'disk':
                    prometheus_query = f'node_filesystem_{field_name}_bytes{{instance=~"$instance",fstype!="tmpfs"}}'
                elif measurement == 'net':
                    if 'recv' in field_name or 'rx' in field_name:
                        prometheus_query = f'irate(node_network_receive_{field_name.replace("recv", "").replace("rx_", "")}_total{{instance=~"$instance"}}[5m])'
                    elif 'sent' in field_name or 'tx' in field_name:
                        prometheus_query = f'irate(node_network_transmit_{field_name.replace("sent", "").replace("tx_", "")}_total{{instance=~"$instance"}}[5m])'
                    else:
                        prometheus_query = f'node_network_{field_name}{{instance=~"$instance"}}'
                else:
                    prometheus_query = f'node_{measurement}_{field_name}{{instance=~"$instance"}}'
            
            # Create new Prometheus target
            return {
                "expr": prometheus_query,
                "refId": target.get('refId', 'A'),
                "intervalFactor": target.get('intervalFactor', 2),
                "legendFormat": target.get('alias', ''),
                "step": 15
            }
        else:
            # Already a Prometheus query or different type
            return targetrmat": target.get('alias', ''),
                "step": 15
    # Update templating variables if they exist
    if 'templating' in dashboard and 'list' in dashboard['templating']:
        for template in dashboard['templating']['list']:
            if template.get('type') == 'query' and 'query' in template:
                # Convert template queries if needed
                if isinstance(template['query'], str):
                    if 'SHOW TAG VALUES' in template['query']:
                        # Convert InfluxDB SHOW TAG VALUES to Prometheus label_values
                        if 'host' in template['query']:
                            template['query'] = 'label_values(node_uname_info, instance)'
                        template['datasource'] = 'Prometheus'
            
            # Update the name from 'host' to 'instance' if needed
            if template.get('name') == 'host':
                template['name'] = 'instance'
                template['query'] = 'label_values(node_uname_info, instance)'
                template['datasource'] = 'Prometheus'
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
    
    # Update templating variables if they exist
    if 'templating' in dashboard and 'list' in dashboard['templating']:
        for template in dashboard['templating']['list']:
            if template.get('type') == 'query' and 'query' in template:
                # Convert template queries if needed
                if isinstance(template['query'], str):
                    if 'SHOW TAG VALUES' in template['query']:
                        # Convert InfluxDB SHOW TAG VALUES to Prometheus label_values
                        if 'host' in template['query']:
                            template['query'] = 'label_values(node_uname_info, instance)'
                        template['datasource'] = '${DS_PROMETHEUS}'
    
    return dashboard

def main():
    dashboard_file = '/home/ubuntu/prometheus-grafana-datascientest/grafana/provisioning/dashboards/System_Overview.json'
    
    print("Converting InfluxDB queries to Prometheus...")
    converted_dashboard = convert_influxdb_to_prometheus(dashboard_file)
    
    # Write the converted dashboard back
    with open(dashboard_file, 'w') as f:
        json.dump(converted_dashboard, f, indent=2)
    
    print("Conversion completed!")

if __name__ == "__main__":
    main()
