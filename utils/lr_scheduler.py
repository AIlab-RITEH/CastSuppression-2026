class LrScheduler():

    def __init__(self, start_epoch, end_epoch, model_lr) -> None:
        self.start_epoch = start_epoch
        self.end_epoch = end_epoch
        self._calculate_step(model_lr)
    
    def _calculate_step(self, model_lr):
        self.step = model_lr / ((self.end_epoch+1)-self.start_epoch)
    
    def reduce_lr_by_step(self, current_epoch, optimizer):
        if self.start_epoch <= current_epoch <= self.start_epoch + self.end_epoch:
            for g in optimizer.param_groups:
                g["lr"] -= self.step
                if g["lr"] < 0:
                    g["lr"] = 0
                print(f"Lr reduced by step. New learning rate: {g['lr']}")
        