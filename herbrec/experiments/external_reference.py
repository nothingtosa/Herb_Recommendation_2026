"""重建历史融合和频率校正的分数，校验后供外部数据实验复用。"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from herbrec.experiments.cross_domain import ROOT, full_scores, read
from herbrec.data.loader import load_data, make_labels
from herbrec.evaluation.evaluation import predictions
from herbrec.experiments.experiment import name_vectors, prepare_output
from herbrec.experiments.feedback_experiment import previous_scores, score_inputs
from herbrec.models.feedback_calibration import enrichment
from herbrec.models.statistical import symptom_matrix
from herbrec.experiments.transfer_submission import read_candidate


def run(args):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    args.batch_size = 256
    f, labels, test, herbs, symptoms = load_data(ROOT/'data')
    sn, hn = name_vectors(args, herbs, symptoms)
    ns, nh = len(symptoms), len(herbs)
    prepare_output(args.output_dir)

    def save(name, train, query, pair):
        hist, *_ = score_inputs(f, labels, train, query, herbs, symptoms, pair, device)
        x = symptom_matrix(f, train, ns)
        q = symptom_matrix(f, query, ns)
        y = make_labels(train, labels, nh, 'cpu').numpy()
        ref = hist[-1]
        corrected = ref*np.exp(enrichment(x,y,q))
        if name=='test':
            for folder, mat in [('result_domain_experts',ref),('result_target_transfer',corrected)]:
                if predictions(mat, query)!=read_candidate(ROOT/folder/'submission.csv',query,nh):
                    raise ValueError(folder)
        np.savez(args.output_dir/(name+'.npz'),train=train,query=query,experts=ref,corrected=corrected)
        print(name,len(query),flush=True)

    for name, folder, part in [('validation','result_domain_validation','validation'),
                              ('audit','result_domain_validation','audit'),
                              ('tail','result_block_control','audit'),
                              ('blocks','result_block_confirm','audit')]:
        split = read(ROOT/folder/'split.json')
        save(name,split['train'],split[part],previous_scores(folder,split[part]))
    query, _, runs = full_scores(args,device,f,labels,test,herbs,symptoms,sn,hn,
                                read(ROOT/'result_transfer/choice.json')['recipe'])
    save('test',sorted(labels),query,[runs['old'],runs['guarded']])


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--features-dir',type=Path,default=ROOT/'features')
    p.add_argument('--output-dir',type=Path,default=ROOT/'result_external_reference')
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    run(p.parse_args())
