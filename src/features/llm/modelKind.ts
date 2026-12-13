

export const isDiffusionModel = (model: {architecture?: string | null}) => /diffusion|llada/i.test(model.architecture ?? '')
