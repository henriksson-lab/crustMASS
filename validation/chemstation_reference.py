"""Write an mzML reference from an independent Rainbow ChemStation decode.

Requires rainbow-api==1.5.2. Pass the extracted MTBLS75 .D directory and
the destination mzML path.
"""

import argparse
import base64

import numpy as np
import rainbow


def binary_array(sink, values, dtype, dtype_id, dtype_name, array_id, array_name):
    payload = base64.b64encode(values.astype(dtype, copy=False).tobytes()).decode("ascii")
    sink.write(
        f'<binaryDataArray encodedLength="{len(payload)}">'
        f'<cvParam cvRef="MS" accession="{dtype_id}" name="{dtype_name}"/>'
        '<cvParam cvRef="MS" accession="MS:1000576" name="no compression"/>'
        f'<cvParam cvRef="MS" accession="{array_id}" name="{array_name}"/>'
        f"<binary>{payload}</binary></binaryDataArray>\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("acquisition")
    parser.add_argument("reference")
    args = parser.parse_args()
    data = rainbow.read(args.acquisition, bin_width=0.05, display_precision=2).get_file("DATA.MS")

    with open(args.reference, "w", encoding="utf-8") as sink:
        sink.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        sink.write('<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">\n')
        sink.write('<cvList count="2">\n')
        sink.write('<cv id="MS" fullName="PSI-MS" URI="https://purl.obolibrary.org/obo/ms.obo"/>\n')
        sink.write('<cv id="UO" fullName="Unit Ontology" URI="https://purl.obolibrary.org/obo/uo.obo"/>\n')
        sink.write('</cvList><fileDescription><fileContent/></fileDescription>\n')
        sink.write('<softwareList count="1"><software id="rainbow" version="1.5.2"/></softwareList>\n')
        sink.write('<instrumentConfigurationList count="1"><instrumentConfiguration id="IC"/></instrumentConfigurationList>\n')
        sink.write('<dataProcessingList count="1"><dataProcessing id="DP">')
        sink.write('<processingMethod order="0" softwareRef="rainbow"/></dataProcessing></dataProcessingList>\n')
        sink.write(f'<run id="chemstation" defaultInstrumentConfigurationRef="IC">')
        sink.write(f'<spectrumList count="{len(data.xlabels)}" defaultDataProcessingRef="DP">\n')

        for index, (time, intensity) in enumerate(zip(data.xlabels, data.data, strict=True)):
            selected = np.flatnonzero(intensity)
            sink.write(f'<spectrum index="{index}" id="scan={index + 1}" defaultArrayLength="{len(selected)}">\n')
            sink.write('<cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="1"/>\n')
            sink.write('<cvParam cvRef="MS" accession="MS:1000127" name="centroid spectrum"/>\n')
            sink.write('<scanList count="1"><scan><cvParam cvRef="MS" accession="MS:1000016" ')
            sink.write(f'name="scan start time" value="{time!s}" unitCvRef="UO" unitAccession="UO:0000031" unitName="minute"/>')
            sink.write('</scan></scanList><binaryDataArrayList count="2">\n')
            binary_array(sink, data.ylabels[selected], "<f8", "MS:1000523", "64-bit float", "MS:1000514", "m/z array")
            binary_array(sink, intensity[selected], "<f4", "MS:1000521", "32-bit float", "MS:1000515", "intensity array")
            sink.write("</binaryDataArrayList></spectrum>\n")

        sink.write("</spectrumList></run></mzML>\n")


if __name__ == "__main__":
    main()
