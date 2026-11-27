from sentence_transformers import SentenceTransformer
from zipfile import ZipFile
from joblib import load
from glob import glob


class SentenceTransformerHandler(object):
    
    def __init__(self):
        super(SentenceTransformerHandler, self).__init__()
        self.initialized = False
        self.embedder = None
        self.clf = None
        self.clf_store = {}
        self.max_clf = 100  # maximum number of classifiers to load
    
    def initialize(self, context):
        """
        Initialize model. This will be called during model loading time
        :param context: Initial context contains model server system properties.
        :return:
        """
        properties = context.system_properties
        model_dir = properties.get("model_dir")        
        try:
            with ZipFile(model_dir + '/pytorch_model.bin',  'r') as zip_ref:
                zip_ref.extractall(model_dir)
        except:
            print('tried unzipping again')
        self.embedder = SentenceTransformer(model_dir)

        # load one classifier
        #self.clf = load(model_dir + '/default.joblib')
        
        # load multiple classifiers
        clf_paths = [p for p in glob(model_dir+'/*.joblib')][:self.max_clf]
        for p in clf_paths:
            model_id = p.split('/')[-1].replace('.joblib', '')
            self.clf_store[model_id] = load(p)
        
        self.initialized = True
    
    def preprocess(self, data):
        """
        Transform raw input into model input data.
        :param batch: list of raw requests, should match batch size
        :return: list of preprocessed model input data
        """
        inputs = data[0].get('data')
        if inputs is None:
            inputs = data[0].get('body')
        sentences = inputs['queries']

        # if multiple classifiers: select by model id
        self.clf = self.clf_store[inputs['model id']]

        return sentences
    
    def inference(self, data):
        """
        Internal inference methods
        :param model_input: transformed model input data
        :return: list of inference output in NDArray
        """
        query_embeddings = self.embedder.encode(data)  # returns np.ndarray, one row per query
        return self.clf.predict_proba(query_embeddings)[:, 1].tolist()  # probability of the positive class per query
    
    def postprocess(self, data):
        """
        Return inference result.
        :param inference_output: list of inference output
        :return: list of predict results
        """
        return [data]