import os
import shutil
import time

prev_p = 'P = 2'
prev_m = 'M = 382'

# directory = '/Users/maxbig/Coursework_multiprocessing/Coursework/LP/experiments/data_lp/mix22'
directory = '/Users/maxbig/SCIP/SCIPOptSuite-9.2.1-Linux/gpt_mix'

files = sorted(os.listdir(directory))
if '.DS_Store' in files:
    files.remove('.DS_Store')
files.sort(key=lambda x: (int(x.split('_')[1]), x.split('_')[0], x.split('_')[2], -int(x.split('_')[-2]), -int(x.split('_')[-1][:-4])))
files = list(filter(lambda x: int(x.split('_')[1]) <= 15, files))
'''
print('\n'.join(files))
qq = input()
'''

for graph_name in files:
    '''
    if graph_name.split('_')[0] != 'layered':
        continue
    '''
        
    P, M = int(graph_name.split('_')[-2]), int(graph_name.split('_')[-1][:-4])
    
    f = open("/Users/maxbig/SCIP/SCIPOptSuite-9.2.1-Linux/make_input_times_step3.py", 'r')
    text = f.read()
    f.close()
    text = text.replace(prev_p, f'P = {P}')
    prev_p = f'P = {P}'
    text = text.replace(prev_m, f'M = {M}')
    prev_m = f'M = {M}'
    f = open("/Users/maxbig/SCIP/SCIPOptSuite-9.2.1-Linux/make_input_times_step3.py", 'w+')
    f.write(text)
    f.close()
    print(graph_name, P, M)
    
    # os.system('python3 /Users/maxbig/SCIP/SCIPOptSuite-9.2.1-Linux/make_input_times_step3.py -i ' + directory + '/' + graph_name + ' -o /Users/maxbig/SCIP/SCIPOptSuite-9.2.1-Linux/experiments/claude_mix_2/inputs/new_no_tr_no_tb_makespan_lb/order/ --skip-existing --makespan-lb-file experiments/claude_mix_2/makespan_lb.json')
    # os.system('python3 /Users/maxbig/SCIP/SCIPOptSuite-9.2.1-Linux/make_input_times_step3.py -i ' + directory + '/' + graph_name + ' -o /Users/maxbig/SCIP/SCIPOptSuite-9.2.1-Linux/experiments/claude_mix_2/inputs/new_tr_no_tb_makespan_lb/order/ -tr --skip-existing --makespan-lb-file experiments/claude_mix_2/makespan_lb.json')
    
    os.system('python3 /Users/maxbig/SCIP/SCIPOptSuite-9.2.1-Linux/make_input_times_step3.py -i ' + directory + '/' + graph_name + ' -o /Users/maxbig/SCIP/SCIPOptSuite-9.2.1-Linux/experiments/gpt_mix/inputs/new_no_tr_tb_makespan_lb/order/ -tb --skip-existing --makespan-lb-file experiments/claude_mix_2/makespan_lb.json')
    os.system('python3 /Users/maxbig/SCIP/SCIPOptSuite-9.2.1-Linux/make_input_times_step3.py -i ' + directory + '/' + graph_name + ' -o /Users/maxbig/SCIP/SCIPOptSuite-9.2.1-Linux/experiments/gpt_mix/inputs/new_tr_tb_makespan_lb/order/ -tr -tb --skip-existing --makespan-lb-file experiments/claude_mix_2/makespan_lb.json')
    
    os.system('python3 /Users/maxbig/SCIP/SCIPOptSuite-9.2.1-Linux/make_input_times_step3.py -i ' + directory + '/' + graph_name + ' -o /Users/maxbig/SCIP/SCIPOptSuite-9.2.1-Linux/experiments/gpt_mix/inputs/new_no_tr_tb/order/ -tb --skip-existing')
    os.system('python3 /Users/maxbig/SCIP/SCIPOptSuite-9.2.1-Linux/make_input_times_step3.py -i ' + directory + '/' + graph_name + ' -o /Users/maxbig/SCIP/SCIPOptSuite-9.2.1-Linux/experiments/gpt_mix/inputs/new_tr_tb/order/ -tr -tb --skip-existing')
    
    # qq = input()
