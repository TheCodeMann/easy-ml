import numpy as np
class easyml:
    def __init__(self,inputs:np.array,targets:np.array,learningrate=0.001):
        self.inputs = inputs
        self.targets = targets
        self.learning_rate=learningrate
        self.learning_rate=np.array(0.001)
        self.weights=np.zeros(inputs[0].size, dtype=np.float64)
        self.bias=0


    def FitSdg(self):     

        for input_row,target in zip(self.inputs,self.targets):
            multiply_input_weighted=input_row*self.weights
            weighted_sum = np.sum(multiply_input_weighted) + self.bias
            error=weighted_sum-target
            derivatives=input_row*error*2
            bias_derivative=error*2

            loss=(error)**2

            self.weights=self.weights-(self.learning_rate*derivatives)
            self.bias=self.bias-(self.learning_rate*bias_derivative)

        

        return self




    def predict(self,inputs:np.array):
        return np.sum(inputs * self.weights, axis=-1) + self.bias
        