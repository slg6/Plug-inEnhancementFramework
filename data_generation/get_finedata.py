from finetuning_data_gen import (
    convert_splitcap, 
    generation_multiP, 
)

def main(dataset_name, enhance_factor=1,et=None):

    dataset_name = dataset_name
    pcapng_path = f"../../dataPcap_flow_/{dataset_name}"          

    print("Step 1: Converting and splitting pcap files...")
    convert_splitcap(
        pcapng_path=pcapng_path,
        is_pcap_label=True
    )

    max_packets = 10    
    enhance_factor = enhance_factor
    samples = 1000     
    trace_max_num=-1 
    print("Step 2: get packet data json...")
    generation_multiP(
        dataset_path=pcapng_path,
        samples =samples,
        select_packet_len=64,     
        enhance_factor=enhance_factor,
        start_index=28,         
        max_packets=max_packets,
        trace_max_num=trace_max_num,
        et=et
    )                             

if __name__ == "__main__":
    pcapng_files = ["mcfp"]
    enhance_factor_list = [1]
    for i in range(len(pcapng_files)):
        file = pcapng_files[i]
        enhance_factor = enhance_factor_list[i]
        print(f"Processing {file}...")
        main(file, enhance_factor)