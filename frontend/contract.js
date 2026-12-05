'use strict';
function parseCanonicalCSV(text,features){
  if(!text.trim())throw Error('Choose a CSV file or paste its full contents, including the header.');
  const lines=text.replace(/^\uFEFF/,'').split(/\r\n|\n|\r/);
  while(lines.length && !lines[lines.length-1].trim())lines.pop();
  const delimiter=lines[0].includes('\t')?'\t':',';
  const parseRow=line=>line.split(delimiter).map(cell=>cell.trim().replace(/^"([^"\r\n]*)"$/,'$1'));
  const header=parseRow(lines.shift());
  if(JSON.stringify(header)!==JSON.stringify(['time_s',...features]))
    throw Error('The CSV header is missing or does not match. Upload the original file, including its header.');
  const rows=lines.map(parseRow);
  if(rows.length!==15)throw Error(`Expected 15 data rows. This input has ${rows.length}.`);
  const columns=features.length+1;
  if(rows.some(row=>row.length!==columns||row.some(cell=>cell==='')))
    throw Error(`Provide all ${columns} numeric columns in every row.`);
  const numeric=rows.map(row=>row.map(Number));
  if(numeric.some(row=>row.some(value=>!Number.isFinite(value))))
    throw Error('All sensor values and timestamps must be finite numbers.');
  return {raw:numeric.map(row=>row.slice(1)),timestamps:numeric.map(row=>row[0])};
}
if(typeof module!=='undefined')module.exports={parseCanonicalCSV};
