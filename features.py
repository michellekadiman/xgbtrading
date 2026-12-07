import pandas as pd
import numpy as np

from typing import List

class IndicatorConstruction():
    def __init__(self,):
        pass
    
    def obervation(self, data:pd.DataFrame):
        return data.shift(1)
    
    def absolute_change(self, data:pd.DataFrame):
        return abs(data.shift(1) - data.shift(2)).ffill()
    
    def previous_absolute_change(self, data:pd.DataFrame):
        return abs(data.shift(2) - data.shift(3)).ffill()
    
    def centered_mean(self, data:pd.DataFrame, l:int):
        return data.shift(1).rolling(l - 1).mean().ffill()
    
    def centered_std(self, data:pd.DataFrame, l:int):
        return data.shift(1).rolling(l - 1).std().ffill()
    
    def left_mean(self, data:pd.DataFrame, l:int):
        return data.shift(int(l / 2)).rolling(int(l / 2 - 1)).mean().ffill()
    
    def left_std(self, data:pd.DataFrame, l:int):
        return data.shift(int(l / 2)).rolling(int(l / 2 - 1)).std().ffill()
    
    def right_mean(self, data:pd.DataFrame, l:int):
        return data.shift(1).rolling(int(l / 2 - 1)).mean().ffill()
    
    def right_std(self, data:pd.DataFrame, l:int):
        return data.shift(1).rolling(int(l / 2 - 1)).std().ffill()
    
    def log_return(self, data:pd.DataFrame, l:int):
        return np.log(data.shift(-l) / data)
    
    def construct_all_indicators(self, data:pd.DataFrame, l_list:List, target_l:int=1):

        ret = self.log_return(data, 1).shift(1)
        
        feats = {}
        feats['observation'] = self.obervation(ret)
        feats['absolute_change'] = self.absolute_change(ret)
        feats['previous_absolute_change'] = self.previous_absolute_change(ret)
        feats['target'] = self.log_return(data, target_l).shift(target_l)
        
        for l in l_list:
            feats[f'centered_mean_{l}'] = self.centered_mean(ret, l)
            feats[f'centered_std_{l}'] = self.centered_std(ret, l)
            feats[f'left_mean_{l}'] = self.left_mean(ret, l)
            feats[f'left_std_{l}'] = self.left_std(ret, l)
            feats[f'right_mean_{l}'] = self.right_mean(ret, l)
            feats[f'right_std_{l}'] = self.right_std(ret, l)
            
        
        all_indicators = pd.concat(feats, axis=1, names=['indicator', 'symbol'])
        all_indicators = all_indicators.stack('symbol', future_stack=True)
        all_indicators = all_indicators.dropna()
        
        train_data = all_indicators.drop(columns='target')
        target_data = all_indicators['target']
        
        return train_data, target_data

class DataSpliter():
    def __init__(self,
                 train_start_date:str,
                 train_end_date:str,
                 valid_start_date:str,
                 valid_end_date:str,
                 test_start_date:str,
                 test_end_date:str):
        self.train_start_date = train_start_date
        self.train_end_date = train_end_date
        self.valid_start_date = valid_start_date
        self.valid_end_date = valid_end_date
        self.test_start_date = test_start_date
        self.test_end_date = test_end_date
        
    def split_data(self, train_data:pd.DataFrame, target_data:pd.DataFrame):
        train_x = train_data.loc[self.train_start_date:self.train_end_date]
        train_y = target_data.loc[self.train_start_date:self.train_end_date]
        
        valid_x = train_data.loc[self.valid_start_date:self.valid_end_date]
        valid_y = target_data.loc[self.valid_start_date:self.valid_end_date]
        
        test_x = train_data.loc[self.test_start_date:self.test_end_date]
        test_y = target_data.loc[self.test_start_date:self.test_end_date]
        
        return train_x, train_y, valid_x, valid_y, test_x, test_y
    
if __name__ == '__main__':
    data = pd.read_parquet('sp500_index_close.parquet')
    ic = IndicatorConstruction()
    print(ic.construct_all_indicators(data, [6, 10]))