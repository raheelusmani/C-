#include <iostream>
#include "BasisFunctions.h"
#include <memory>
#include <string>

#include "Global.h"
#include <petsc.h>         
#include "myMesh.h"

#include <vector>
#include <set>
#include <cmath>


#include <vtkSmartPointer.h>
#include <vtkUnstructuredGrid.h>
#include <vtkPoints.h>
#include <vtkDoubleArray.h>
#include <vtkXMLUnstructuredGridWriter.h>
#include <vtkQuad.h>
#include <vtkTriangle.h>
#include <vtkTriangleFilter.h>
#include <vtkPointData.h>

/*#include <vtkSmartPointer.h>
#include <vtkUnstructuredGrid.h>
#include <vtkPoints.h>
#include <vtkDoubleArray.h>
#include <vtkXMLUnstructuredGridWriter.h>
#include <vtkTriangle.h>
#include <vtkPointData.h>
#include <vtkQuad.h> */
// ======================================================
// Extract all boundary nodes for a given boundary tag
// ======================================================
std::vector<int> getBoundaryNodes(myMesh& Mesh, int boundaryTag)
{
    std::set<int> uniqueNodes;

    // Loop over all boundary patches
    for (auto& bpt : Mesh.BoundaryPatches)
    {
        // Only select the patch with the desired tag
        if (bpt->getTag() != boundaryTag)
            continue;

        int nElem = bpt->getNumberOfElements();

        // Loop over elements in that patch
        for (int e = 0; e < nElem; e++)
        {
            const std::vector<int>& conn = bpt->elemConn[e];

            // Insert all nodes of this element
            for (int node : conn)
                uniqueNodes.insert(node);
        }
    }

    // Convert set to vector and return
    return std::vector<int>(uniqueNodes.begin(), uniqueNodes.end());
}
 


////Apply Dirichlet BCs to the system
void applyDirichlet(Eigen::MatrixXd& K,
                    Eigen::MatrixXd& F,
                    int dof,
                    double value)
{
    int size = K.rows();

    // Zero row
    for(int j = 0; j < size; j++)
        K(dof, j) = 0.0;

    // Zero column
    for(int i = 0; i < size; i++)
        K(i, dof) = 0.0;

    // Put 1 on diagonal
    K(dof, dof) = 1.0;
    double pi = 3.14;
    
    F(dof) = value;
    //F(dof) = cosh(pi * xc) - (1.0/tanh(pi)) * sinh(pi * yc) * sin(pi * xc);
}
//==================================================//
// Basis functions and their derivatives for a 4-node quad
//==================================================//


int main(int argc, char** argv)
{
    // ────────────────────────────────────────────────
    // Initialize PETSc + MPI
    // ────────────────────────────────────────────────
    PetscErrorCode ierr;
    ierr = PetscInitialize(&argc, &argv, NULL, NULL);  CHKERRQ(ierr);

    // Now it's safe to create myMesh
    auto Mesh = std::make_shared<myMesh>();

    std::string filename = "Ldomain.msh";
    std::cout << "Trying to read: " << filename << "\n";

    int status = Mesh->readInputGMSH(filename);
    if (status != 0) {
        std::cerr << "readInputGMSH failed (code " << status << ")\n";
        PetscFinalize();
        return 1;
    }
 

MatrixXd grade(2,3);
int dof = 1;
int total_dof =Mesh->nNode_global*dof;
Eigen::MatrixXd Kglobal = Eigen::MatrixXd::Zero(total_dof,total_dof);
Eigen::MatrixXd Fglobal(total_dof,1);
Eigen::MatrixXd Soln_specified(total_dof,1);
Eigen::MatrixXd Dof_fixed(4,1);
Eigen::MatrixXd Dof_free(2,1);
vector<int> nodeNums, nodeNumsPres;
vector<double>  gpts1, gpts2, gwts, elemVolGP;
double  xNode[50], yNode[50];
double Ae=0;
double mu= 1.0;
double f=20.0;
int ngp =3;
//vector<int>nodeNumsPresAll(nelem);

// ======================================================
// ELEMENT LOOP
// ======================================================
for (int ee = 0; ee < Mesh->nElem_global; ee++)
{
    std::vector<int> nodeNums = Mesh->elemConn[ee];
    int npElem = nodeNums.size();
    int ndof = npElem * dof; // degrees of freedom for this element
    Eigen::MatrixXd Ke = Eigen::MatrixXd::Zero(ndof, ndof);
    Eigen::MatrixXd Fe = Eigen::MatrixXd::Zero(ndof, 1);


    // --------------------------------------------------
    // Get physical coordinates of element nodes
    // --------------------------------------------------xNode = Mesh->NodePosOrig((globalNode),0);
    //double xNode[4], yNode[4];
    std::vector<double> xNode(npElem), yNode(npElem);
    for (int i = 0; i < npElem; i++)
    {
        int globalNode = Mesh->node_map_get_old[nodeNums[i]];

        xNode[i] = Mesh->NodePosOrig[globalNode][0];
        yNode[i] = Mesh->NodePosOrig[globalNode][1];
    }
    std::cout << "NpElem = " << npElem << "\n";
    // --------------------------------------------------
    // 3-Point Gauss Quadrature for triangle
    // -4 points for quadrilateral
    // --------------------------------------------------
    //double gwts[4]  = {1.0 , 1.0 , 1.0 ,1.0};
    //double gpts1[4] = {-1.0/sqrt(3.0), 1.0/sqrt(3.0),-1.0/sqrt(3.0), 1.0/sqrt(3.0)};
    //double gpts2[4] = {-1.0/sqrt(3.0),-1.0/sqrt(3.0), 1.0/sqrt(3.0), 1.0/sqrt(3.0)};

  
    // --------------------------------------------------
    // GAUSS LOOP
    // --------------------------------------------------
    if (npElem == 4)
    {
        gpts1.resize(4);
        gpts2.resize(4);
        gwts.resize(4);
        gwts[0] = 1.0; gwts[1] = 1.0; gwts[2] = 1.0; gwts[3] = 1.0;
        gpts1[0] = -1.0/sqrt(3.0); gpts1[1] = 1.0/sqrt(3.0); gpts1[2] = -1.0/sqrt(3.0); gpts1[3] = 1.0/sqrt(3.0);
        gpts2[0] = -1.0/sqrt(3.0); gpts2[1] = -1.0/sqrt(3.0); gpts2[2] = 1.0/sqrt(3.0); gpts2[3] = 1.0/sqrt(3.0);   
    } 
    else if (npElem == 3)
    {
        gpts1.resize(3);
        gpts2.resize(3);
        gwts.resize(3);
        gpts1[0] = 1.0/6.0; gpts2[0] = 1.0/6.0;
        gpts1[1] = 2.0/3.0; gpts2[1] = 1.0/6.0;
        gpts1[2] = 1.0/6.0; gpts2[2] = 2.0/3.0;

        gwts[0] = 1.0/6.0; gwts[1] = 1.0/6.0; gwts[2] = 1.0/6.0;
    }
    else
    {
        std::cerr << "Unsupported element type with " << npElem << " nodes.\n";
        continue;
    }
    int nGP = gwts.size();
    for (int gp = 0; gp < nGP; gp++)
    {
        double xi  = gpts1[gp];
        double eta = gpts2[gp];
        double w   = gwts[gp];

    
        Eigen::MatrixXd Jacobian = Eigen::MatrixXd::Zero(2,2);

        for (int a = 0; a < npElem; a++)
        {
            double dN_dxi  = dBasisFunction_dxi(a,npElem, xi, eta);

            double dN_deta = dBasisFunction_deta(a,npElem, xi, eta);

            Jacobian(0,0) += dN_dxi  * xNode[a];
            Jacobian(0,1) += dN_dxi  * yNode[a];
            Jacobian(1,0) += dN_deta * xNode[a];
            Jacobian(1,1) += dN_deta * yNode[a];
        }

        double detJ = Jacobian.determinant();
        Eigen::MatrixXd invJ = Jacobian.inverse();

        // --------------------------------------------------
        // Compute Global Gradient Matrix
        // --------------------------------------------------
        Eigen::MatrixXd Ge = Eigen::MatrixXd::Zero(2,npElem);
        
        for (int a = 0; a < npElem; a++)
        {
            double dN_dxi  = dBasisFunction_dxi(a,npElem, xi, eta);
            double dN_deta = dBasisFunction_deta(a,npElem, xi, eta);

            Ge(0,a) = invJ(0,0)*dN_dxi + invJ(0,1)*dN_deta;
            Ge(1,a) = invJ(1,0)*dN_dxi + invJ(1,1)*dN_deta;
        }

        // --------------------------------------------------
        // Stiffness Contribution
        // --------------------------------------------------
        Ke += mu * (Ge.transpose() * Ge) * detJ * w;
        // -------------------------------------------------
        // Force Contribution (assuming f=1.0)
        // --------------------------------------



        for (int a = 0; a < npElem; a++)
        {
            double N_a = BasisFunction(a,npElem, xi, eta);
            Fe(a,0) += f * N_a * detJ * w;
        }
    }


    // ==================================================
    // ASSEMBLY INTO GLOBAL MATRICES
    // ==================================================,

 for(int a = 0; a < npElem; a++)
{
    int node_a = nodeNums[a];

    for(int da = 0; da < dof; da++)
    {
        int global_row = node_a*dof + da;

        Fglobal(global_row) += Fe(a*dof + da);

        for(int b = 0; b < npElem; b++)
        {
            int node_b = nodeNums[b];

            for(int db = 0; db < dof; db++)
            {
                int global_col = node_b*dof + db;

                Kglobal(global_row, global_col)
                    += Ke(a*dof + da, b*dof + db);
            }
        }
    }
}
}

// ======================================================
// PRINT RESULTS
// ======================================================

std::cout << "Kglobal = \n" << Kglobal << std::endl;
std::cout << "Fglobal = \n" << Fglobal << std::endl;
 //Apppying BCs
    std::set<int> uniqueNodes;


   for (auto& bpt : Mesh->BoundaryPatches)
    {
    int nElem = bpt->getNumberOfElements();

    for (int e = 0; e < nElem; e++)
    {
        for (int node : bpt->elemConn[e])
            uniqueNodes.insert(node);
    }
    }
   for(int node : uniqueNodes)
    {
    int dof_index = node * dof; 

    applyDirichlet(Kglobal, Fglobal, dof_index, 0.0);
    //applyDirichlet(Kglobal, Fglobal, dof_y, 2.0);
    std::cout << "Applied Dirichlet BCs at node " << node << " (DOF " << dof_index << ")\n";
 
    }
       std::cout << "Updated Kglobal:\n" << Kglobal << "\n";
    std::cout << "Updated Fglobal:\n" << Fglobal << "\n";
Eigen::VectorXd solution = Kglobal.colPivHouseholderQr().solve(Fglobal);
std::cout << "Solution:\n" << solution << "\n";

//VTK Visualization
// ======================================================
//VTK VISUALIZATION
// ======================================================

vtkSmartPointer<vtkUnstructuredGrid> uGrid =
    vtkSmartPointer<vtkUnstructuredGrid>::New();

vtkSmartPointer<vtkPoints> points =
    vtkSmartPointer<vtkPoints>::New();

vtkSmartPointer<vtkDoubleArray> solArray =
    vtkSmartPointer<vtkDoubleArray>::New();

solArray->SetName("Solution");
solArray->SetNumberOfComponents(1);
solArray->SetNumberOfTuples(Mesh->nNode_global);

// ------------------------------------------------------
// Add Nodes + Solution Values
// ------------------------------------------------------
for(int i = 0; i < Mesh->nNode_global; i++)
{
    double x = Mesh->NodePosOrig[i][0];
    double y = Mesh->NodePosOrig[i][1];
    double z = 0.0;

    points->InsertNextPoint(x,y,z);

    solArray->SetValue(i, solution(i));
}

// ------------------------------------------------------
// Add Elements (Triangles)
// ------------------------------------------------------
for(int ee = 0; ee < Mesh->nElem_global; ee++)
{
    std::vector<int> nodeNums = Mesh->elemConn[ee];

    if(nodeNums.size() == 4)
{
    vtkSmartPointer<vtkQuad> quad =
        vtkSmartPointer<vtkQuad>::New();

    for(int j = 0; j < 4; j++)
        quad->GetPointIds()->SetId(j, nodeNums[j]);

    uGrid->InsertNextCell(quad->GetCellType(),
                          quad->GetPointIds());
}
else if(nodeNums.size() == 3)
{
    vtkSmartPointer<vtkTriangle> tri =
        vtkSmartPointer<vtkTriangle>::New();

    for(int j = 0; j < 3; j++)
        tri->GetPointIds()->SetId(j, nodeNums[j]);

    uGrid->InsertNextCell(tri->GetCellType(),
                          tri->GetPointIds());
}
}

// ------------------------------------------------------
// Attach Data To Grid
// ------------------------------------------------------
uGrid->SetPoints(points);
uGrid->GetPointData()->SetScalars(solArray);

// ------------------------------------------------------
// Write File
// ------------------------------------------------------
vtkSmartPointer<vtkXMLUnstructuredGridWriter> writer =
    vtkSmartPointer<vtkXMLUnstructuredGridWriter>::New();

writer->SetFileName("solution.vtu");
writer->SetInputData(uGrid);
writer->Write();

std::cout << "VTK file written: solution.vtu\n";



    return 0;
}