/** Input requirements shared by the Cosmos form and its launch guard. */
export function cosmosInputErrors(c:{task:string;prompt:string;num_frames:number;width:number;inference_steps:number;domain:string},image:string,rawActions:string,domains:Record<string,number>):string[]{
  const errors:string[]=[]
  if(!c.prompt.trim())errors.push('Опишите видео в поле «Описание мира».')
  else if(c.prompt.length>16000)errors.push('Описание мира должно быть не длиннее 16 000 символов.')
  if(c.task!=='text2video'&&!image)errors.push('Добавьте изображение в поле «Начальный кадр».')
  if(!Number.isInteger(c.num_frames)||c.num_frames<5||c.num_frames>241||(c.num_frames-1)%4!==0)errors.push('Число кадров: от 5 до 241, по формуле 4k+1 (например, 17, 33 или 49).')
  if(!Number.isInteger(c.width)||c.width<256||c.width>1280||c.width%16!==0)errors.push('Ширина должна быть кратна 16 и находиться в диапазоне 256–1280.')
  if(!Number.isInteger(c.inference_steps)||c.inference_steps<1||c.inference_steps>100)errors.push('Число шагов генерации должно быть целым от 1 до 100.')
  if(c.task==='forward_dynamics'){
    const dim=domains[c.domain]
    if(!dim)errors.push('Выберите поддерживаемый embodiment.')
    try{
      const rows:unknown=JSON.parse(rawActions)
      if(!Array.isArray(rows)||rows.length<4||rows.length>240||rows.length%4!==0)errors.push('Действия: JSON-массив из 4, 8, …, 240 строк.')
      else if(dim&&rows.some(row=>!Array.isArray(row)||row.length!==dim||row.some(x=>typeof x!=='number'||!Number.isFinite(x))))errors.push(`Для ${c.domain} каждая строка действий должна содержать ${dim} конечных чисел.`)
    }catch{errors.push('Действия должны быть корректным JSON-массивом.')}
  }
  return errors
}
