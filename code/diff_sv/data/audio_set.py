import os
from dataclasses import dataclass

@dataclass
class TestItem:
    key: str
    path: str

@dataclass
class TestTrial:
    key1: str
    key2: str
    label: str
    
class AudioSet:
    # @property
    # def dev_set(self):
    #     return self.__dev_set

    @property
    def eval_set(self):
        return self.__eval_set

    # @property
    # def dev_trials(self):
    #     return self.__dev_trials

    @property
    def eval_trials(self):
        return self.__eval_trials

    def __init__(self, path_eval_trial):
        
        # dev_set
        # self.__dev_set = []
        # self._parse_item(path_dev, self.__dev_set)

        # dev_set
        self.__eval_set = []
        self._parse_item(path_eval_trial, self.__eval_set)
        
        # test_trials
        # self.__dev_trials = self._parse_trials(path_dev_trial)
        
        # test_trials
        self.__eval_trials = self._parse_trials(path_eval_trial)
        
    def _parse_item(self, path, dataset):
        dict = {}
        with open(path) as f: 
            next(f) # Skip the header line
            for line in f: # Iterate directly over the file object
                strI = line.split(',')
                file_path_1 = strI[0].replace('\n', '')
                file_path_2 = strI[2].replace('\n', '')
                key_1 = file_path_1.split('/')[-1].split('.')[0]
                key_2 = file_path_2.split('/')[-1].split('.')[0]
                
                dict[key_1] = file_path_1
                dict[key_2] = file_path_2
            
            for key, value in dict.items():
                dataset.append(
                    TestItem(
                        path=value,
                        key=key
                    )
                )
            print(f"Eval set is {len(dataset)}")

    def _parse_trials(self, path):
        trials = []

        with open(path) as f: 
            next(f) # Skip the header line
            for line in f: # Iterate directly over the file object
                strI = line.split(',')
                trials.append(
                    TestTrial(
                        key1=strI[0].split('/')[-1].split('.')[0].replace('\n', ''),
                        key2=strI[2].split('/')[-1].split('.')[0].replace('\n', ''),
                        label='0' if strI[4].strip() == 'neg' else '1'
                    )
                )
        
        
        print(f"__eval_trials is {len(trials)}")
        
        return trials