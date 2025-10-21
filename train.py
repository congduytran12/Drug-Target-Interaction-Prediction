import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tdc.multi_pred import DTI
from DeepPurpose import utils
from DeepPurpose import  DTI as models
import warnings
warnings.filterwarnings("ignore")

data = DTI(name = 'BindingDB_Kd')
data.harmonize_affinities(mode = 'max_affinity') 

split = data.get_split()

train_df= pd.DataFrame.from_dict(split['train'])
validate_df= pd.DataFrame.from_dict(split['valid'])
test_df= pd.DataFrame.from_dict(split['test'])

df = pd.concat([train_df,validate_df,test_df])
df.to_csv('BindingDB.csv')

df = df.dropna()
df = df[(df['Y'] >= 0.001) & (df['Y'] <= 1000000)]
df.reset_index(drop = True, inplace = True)

df['Y'] = MinMaxScaler(feature_range=(0, 100)).fit(df[['Y']]).transform(df[['Y']])

X_drugs = df['Drug'].to_numpy(dtype='<U92')
X_target = df['Target'].to_numpy(dtype='<U2549')
Y = df['Y'].to_numpy()

drug_encoding, target_encoding = 'Transformer', 'CNN'

train, val, test = utils.data_process(X_drugs, X_target, Y, drug_encoding, target_encoding, 
                                    split_method='random', frac=[0.7,0.1,0.2], random_seed=1)

config = utils.generate_config(drug_encoding = drug_encoding, target_encoding = target_encoding, 
                            cls_hidden_dims = [1024,1024,512], train_epoch = 30, LR = 0.0001, 
                            batch_size = 128, hidden_dim_drug = 128, mpnn_hidden_size = 128,
                            mpnn_depth = 3, cnn_target_filters = [32,64,96], cnn_target_kernels = [4,8,12])

model = models.model_initialize(**config)

model.train(train, val, test)
model.save_model('./DTI_Model')